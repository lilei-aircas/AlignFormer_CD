import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from torch.optim import lr_scheduler
from thop import profile
from einops import rearrange
import models
from models.help_funcs import Transformer, TransformerDecoder, TwoLayerConv2d
from models.AFAM_module import AFAMBlock
from models.swin import SwinTransformer

###############################################################################
# Helper Functions
# our source code is modified from the BIT-CD (The paper at [IEEE TGRS](https://ieeexplore.ieee.org/document/9491802))
###############################################################################

def get_scheduler(optimizer, args):
    """Return a learning rate scheduler
    Parameters:
        optimizer          -- the optimizer of the network
        args (option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions．　
                              opt.lr_policy is the name of learning rate policy: linear | step | plateau | cosine

    For 'linear', we keep the same learning rate for the first <opt.niter> epochs
    and linearly decay the rate to zero over the next <opt.niter_decay> epochs.
    For other schedulers (step, plateau, and cosine), we use the default PyTorch schedulers.
    See https://pytorch.org/docs/stable/optim.html for more details.
    """
    if args.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - epoch / float(args.max_epochs + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif args.lr_policy == 'step':
        step_size = args.max_epochs//3
        # args.lr_decay_iters
        scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', args.lr_policy)
    return scheduler


class Identity(nn.Module):
    def forward(self, x):
        return x


def get_norm_layer(norm_type='instance'):
    """Return a normalization layer
    Parameters:
        norm_type (str) -- the name of the normalization layer: batch | instance | none

    For BatchNorm, we use learnable affine parameters and track running statistics (mean/stddev).
    For InstanceNorm, we do not use learnable affine parameters. We do not track running statistics.
    """
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == 'none':
        norm_layer = lambda x: Identity()
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
     # dat init
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


def init_weights_func(m, init_type='normal', init_gain=0.02):  # define the initialization function
    classname = m.__class__.__name__
    if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
        if init_type == 'normal':
            init.normal_(m.weight.data, 0.0, init_gain)
        elif init_type == 'xavier':
            init.xavier_normal_(m.weight.data, gain=init_gain)
        elif init_type == 'kaiming':
            init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        elif init_type == 'orthogonal':
            init.orthogonal_(m.weight.data, gain=init_gain)
        else:
            raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
        if hasattr(m, 'bias') and m.bias is not None:
            init.constant_(m.bias.data, 0.0)
    elif classname.find('BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
        init.normal_(m.weight.data, 1.0, init_gain)
        init.constant_(m.bias.data, 0.0)
    print('initialize network with %s' % init_type)


def init_net(net, gpu_ids=[]):
    """Initialize a network: 1. register CPU/GPU device (with multi-GPU support); 2. initialize the network weights
    Parameters:
        net (network)      -- the network to be initialized
        init_type (str)    -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        gain (float)       -- scaling factor for normal, xavier and orthogonal.
        gpu_ids (int list) -- which GPUs the network runs on: e.g., 0,1,2

    Return an initialized network.
    """
    if len(gpu_ids) > 0:
        assert(torch.cuda.is_available())
        net.to(gpu_ids[0])
        if len(gpu_ids) > 1:
            net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs
    return net


def define_G(args, gpu_ids=[]):

    if args.net_G == 'alignformer_2222_96_48_G1_d2_w13_Multilayer_align_gridflow_V0.611':
        checkpoint_file = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/swin/swin_tiny_patch4_window7_224_20220317-1cdeb081.pth'  # noqa
        # checkpoint_file = "swin_tiny_patch4_window7_224_20220317-1cdeb081.pth"
        net = BASE_Transformer(output_nc=2, init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file))

    elif args.net_G == 'alignformer_2222_96_48_G1_d2_w31_Multilayer_align_gridflow_V0.611':
        checkpoint_file = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/swin/swin_tiny_patch4_window7_224_20220317-1cdeb081.pth'  # noqa
        # checkpoint_file = "swin_tiny_patch4_window7_224_20220317-1cdeb081.pth"
        net = BASE_Transformer(output_nc=2, init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file))

    else:
        raise NotImplementedError('Generator model name [%s] is not recognized' % args.net_G)
    return init_net(net, gpu_ids)

###############################################################################
# main Functions
###############################################################################

class BASE_Transformer(SwinTransformer):
    """
    swin_transformer of 8 downsampling + three AFAM modules + feature Differencing + a small classifier
    """
    def __init__(self, output_nc, init_cfg):
        super(BASE_Transformer, self).__init__()
        super().__init__(init_cfg=init_cfg)
        self.grids = []
        self.flows = []
        self.reference_points = []
        self.output_nc = output_nc

        self.upsamplex2 = nn.Upsample(scale_factor=2, mode='bilinear')
        self.upsamplex4 = nn.Upsample(scale_factor=4, mode='bilinear')

        self.conv_pred_layer4 = nn.Conv2d(768, 48, kernel_size=1, padding=0)
        self.conv_pred_layer3 = nn.Conv2d(384, 48, kernel_size=1, padding=0)
        self.conv_pred_layer2 = nn.Conv2d(192, 48, kernel_size=1, padding=0)

        self.AFAMBlock_2 = AFAMBlock(embed_dims=48, num_heads=1, align_depth=2, window_size=13)
        self.AFAMBlock_3 = AFAMBlock(embed_dims=48, num_heads=1, align_depth=2, window_size=13)
        self.AFAMBlock_4 = AFAMBlock(embed_dims=48, num_heads=1, align_depth=2, window_size=13)

        self.classifier = TwoLayerConv2d(in_channels=48, out_channels=self.output_nc)
        self.apply(init_weights_func)
        self.init_weights()


    def forward(self, x1, x2):              ##### multi-layer align V0.611
        # forward backbone by swin_transformer
        x1_layer1, x1_layer2, x1_layer3, x1_layer4 = self.forward_single(x1)
        x2_layer1, x2_layer2, x2_layer3, x2_layer4 = self.forward_single(x2)      # torch.Size([b, 128, 64, 64])

        x1_layer2 = self.conv_pred_layer2(x1_layer2)
        x2_layer2 = self.conv_pred_layer2(x2_layer2)
        x1_layer2 = self.upsamplex2(x1_layer2)
        x2_layer2 = self.upsamplex2(x2_layer2)

        x1_layer3 = self.conv_pred_layer3(x1_layer3)
        x2_layer3 = self.conv_pred_layer3(x2_layer3)
        x1_layer3 = self.upsamplex2(x1_layer3)
        x2_layer3 = self.upsamplex2(x2_layer3)

        x1_layer4 = self.conv_pred_layer4(x1_layer4)
        x2_layer4 = self.conv_pred_layer4(x2_layer4)
        x1_layer4 = self.upsamplex2(x1_layer4)
        x2_layer4 = self.upsamplex2(x2_layer4)

        # feature alignment by AFAM_module
        x2_layer2_align, grid_layer_2, reference_points_layer_2 = self.AFAMBlock_2(x1_layer2, x2_layer2, grid=None)

        # feature differencing for layer2
        # x_layer2 = torch.abs(x1_layer2 - x2_layer2_align)

        x2_layer3_cat = torch.cat([x2_layer2.unsqueeze(1),
                                   x2_layer3.unsqueeze(1)], dim=1)

        x2_layer3_align, grid_layer_3, reference_points_layer_3 = self.AFAMBlock_3(x1_layer3, x2_layer3_cat, grid=grid_layer_2)

        # feature differencing for layer3
        # x_layer3 = torch.abs(x1_layer3 - x2_layer3_align)

        x2_layer4_cat = torch.cat([x2_layer2.unsqueeze(1),
                                   x2_layer3.unsqueeze(1),
                                   x2_layer4.unsqueeze(1)], dim=1)

        x2_layer4_align, grid_layer_4, reference_points_layer_4 = self.AFAMBlock_4(x1_layer4, x2_layer4_cat, grid=grid_layer_3)

        # feature differencing for layer4
        x_layer4 = torch.abs(x1_layer4 - x2_layer4_align)
        x = x_layer4
        # x = x_layer2 + x_layer3 + x_layer4
        x = self.upsamplex4(x)
        x = self.classifier(x)
        return x






