import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm  as spectral_norm
from scipy.stats import truncnorm 


device = 'cuda:0'


def truncated_noise_sample(batch_size=1, dim_z=128, truncation=1., seed=None):
    """ Create a truncated noise vector.
        Params:
            batch_size: batch size.
            dim_z: dimension of z
            truncation: truncation value to use
            seed: seed for the random generator
        Output:
            array of shape (batch_size, dim_z)
    """
    state = None if seed is None else np.random.RandomState(seed)
    values = truncnorm.rvs(-1, 1, size=(batch_size, dim_z), random_state=state).astype(np.float32)
    return truncation * values


def add_sn(m):

    if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d,nn.Linear)):

        return spectral_norm(m)

    else:
        return

class PixelNorm(nn.Module):
    
    def __init__(self):
        super().__init__()

    def forward(self, input):
        return input / torch.sqrt(torch.mean(input ** 2, dim=1, keepdim=True)
                                  + 1e-8)

# def weights_init_orthogonal(net):
#     for m in net.modules():
#         if isinstance(m, (nn.Conv2d,nn.ConvTranspose2d, nn.Linear)):
#             nn.init.orthogonal(m.weight)


def weights_init_orthogonal(m):
    classname = m.__class__.__name__
    # To initialize weights for Conv2d
    if classname.find('Conv2d') != -1:
        nn.init.orthogonal(m.weight)
    
    # To initialize weights for Conv2d_transpose
    elif classname.find('ConvTranspose2d') != -1:
        nn.init.orthogonal(m.weight)
    
    # To initilize weights for batch_norm
    elif classname.find('Norm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)

def weights_init(m):
    classname = m.__class__.__name__
    # To initialize weights for Conv2d
    if classname.find('Conv2d') != -1:
        torch.nn.init.xavier_uniform_(m.weight)
    
    # To initialize weights for Conv2d_transpose
    elif classname.find('ConvTranspose2d') != -1:
        torch.nn.init.xavier_uniform_(m.weight)
    
    # To initilize weights for batch_norm
    # elif classname.find('Norm') != -1:
    #     m.weight.data.normal_(1.0, 0.02)
    #     m.bias.data.fill_(0)

class swash(nn.Module):

    def __init__(self):

        super(swash,self).__init__()

        self.sig = nn.Sigmoid()

    def forward(self,x):

        a = self.sig(x)
        b = a * x

        return b


class conv_block(nn.Module):

    def __init__(self,block_type,in_channels,out_channels,kernel_size,strides,padding,batch_norm,spectral_norm_val,activation):

        super(conv_block,self).__init__()

        self.block = block_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.batch_norm = batch_norm
        self.spectral_norm_val = spectral_norm_val
        self.activation = activation



        if(self.block == 'conv' and spectral_norm_val == True):

            self.conv_1 = (nn.Conv2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding))

        elif(self.block == 'conv'  and spectral_norm_val == False):
            self.conv_1 = nn.Conv2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding)

        elif(self.block == 'conv_T'  and spectral_norm_val == False):
            self.conv_1 = nn.ConvTranspose2d(self.in_channels,self.out_channels,self.kernel_size
                ,self.strides,self.padding)

        elif(self.block == 'conv_T' and spectral_norm_val == True):

            self.conv_1 = (nn.ConvTranspose2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding))    


        if(self.batch_norm == True):

            self.bn_1 = nn.BatchNorm2d(self.out_channels)
            # self.bn_1 = PixelNorm()

        if(activation == 'ReLu'):

            self.activation_fun = nn.ReLU(inplace = True)

        elif(activation == 'LeakyReLu'):

            self.activation_fun = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

        elif(activation == 'Swash'):

            self.activation_fun = swash()

        else:

            self.activation_fun = nn.LeakyReLU(negative_slope = 0.2,inplace = True)


    def forward(self,x):

        if(self.batch_norm == True):

            x = self.activation_fun(self.bn_1(self.conv_1(x)))

        else:

            x = self.activation_fun(self.conv_1(x))

        return x


class conv_block_ln(nn.Module):

    def __init__(self,block_type,in_channels,out_channels,kernel_size,strides,padding,batch_norm,spectral_norm_val,activation,ln_val):

        super(conv_block_ln,self).__init__()

        self.block = block_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.batch_norm = batch_norm
        self.spectral_norm_val = spectral_norm_val
        self.activation = activation



        if(self.block == 'conv' and spectral_norm_val == True):

            self.conv_1 = (nn.Conv2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding))

        elif(self.block == 'conv'  and spectral_norm_val == False):
            self.conv_1 = nn.Conv2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding)

        elif(self.block == 'conv_T'  and spectral_norm_val == False):
            self.conv_1 = nn.ConvTranspose2d(self.in_channels,self.out_channels,self.kernel_size
                ,self.strides,self.padding)

        elif(self.block == 'conv_T' and spectral_norm_val == True):

            self.conv_1 = (nn.ConvTranspose2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding))    


        if(self.batch_norm == True):

            # self.bn_1 = nn.BatchNorm2d(self.out_channels)
            self.bn_1 = nn.LayerNorm([self.out_channels,ln_val,ln_val])
            # self.bn_1 = PixelNorm()

        if(activation == 'ReLu'):

            self.activation_fun = nn.ReLU(inplace = True)

        elif(activation == 'LeakyReLu'):

            self.activation_fun = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

        elif(activation == 'Swash'):

            self.activation_fun = swash()

        else:

            self.activation_fun = nn.LeakyReLU(negative_slope = 0.2,inplace = True)


    def forward(self,x):

        if(self.batch_norm == True):

            x = self.activation_fun(self.bn_1(self.conv_1(x)))

        else:

            x = self.activation_fun(self.conv_1(x))

        return x

class conv_block_CBN(nn.Module):

    def __init__(self,block_type,in_channels,out_channels,kernel_size,strides,padding,batch_norm,spectral_norm_val,activation,cond_channels = 64):

        super().__init__()

        self.block = block_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.batch_norm = batch_norm
        self.spectral_norm_val = spectral_norm_val
        self.activation = activation



        if(self.block == 'conv' and spectral_norm_val == True):

            self.conv_1 = (nn.Conv2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding))

        elif(self.block == 'conv'  and spectral_norm_val == False):
            self.conv_1 = nn.Conv2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding)

        elif(self.block == 'conv_T'  and spectral_norm_val == False):
            self.conv_1 = nn.ConvTranspose2d(self.in_channels,self.out_channels,self.kernel_size
                ,self.strides,self.padding)

        elif(self.block == 'conv_T' and spectral_norm_val == True):

            self.conv_1 = (nn.ConvTranspose2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding))    


        if(self.batch_norm == True):

            self.bn_1 = ConditionalBatchNorm2d(self.out_channels,cond_channels)
            # self.bn_1 = PixelNorm()

        if(activation == 'ReLu'):

            self.activation_fun = nn.ReLU(inplace = True)

        elif(activation == 'LeakyReLu'):

            self.activation_fun = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

        elif(activation == 'Swash'):

            self.activation_fun = swash()

        else:

            self.activation_fun = nn.LeakyReLU(negative_slope = 0.2,inplace = True)


    def forward(self,x,y):

        if(self.batch_norm == True):

            x = self.activation_fun(self.bn_1(self.conv_1(x),y))

        else:

            x = self.activation_fun(self.conv_1(x))

        return x


class conv_block_CBN_up(nn.Module):

    def __init__(self,block_type,in_channels,out_channels,kernel_size,strides,padding,batch_norm,spectral_norm_val,activation,ln_val):

        super().__init__()

        self.block = block_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.batch_norm = batch_norm
        self.spectral_norm_val = spectral_norm_val
        self.activation = activation



        if(self.block == 'conv' and spectral_norm_val == True):

            self.conv_1 = (nn.Conv2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding))

        elif(self.block == 'conv'  and spectral_norm_val == False):
            self.conv_1 = nn.Conv2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding)

        elif(self.block == 'conv_T'  and spectral_norm_val == False):
            self.conv_1 = nn.ConvTranspose2d(self.in_channels,self.out_channels,self.kernel_size
                ,self.strides,self.padding)

        elif(self.block == 'conv_T' and spectral_norm_val == True):

            self.conv_1 = (nn.ConvTranspose2d(self.in_channels,self.out_channels
                ,self.kernel_size,self.strides,self.padding))    


        if(self.batch_norm == True):

            self.bn_1 = ConditionalBatchNorm2d(self.out_channels,ln_val)
            # self.bn_1 = PixelNorm()

        if(activation == 'ReLu'):

            self.activation_fun = nn.ReLU(inplace = True)

        elif(activation == 'LeakyReLu'):

            self.activation_fun = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

        elif(activation == 'Swash'):

            self.activation_fun = swash()

        else:

            self.activation_fun = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

        self.u1 = nn.Upsample(scale_factor = 2)

    def forward(self,x,y):

        if(self.batch_norm == True):

            x = self.u1(self.activation_fun(self.bn_1(self.conv_1(x),y)))

        else:

            x = self.u1(self.activation_fun(self.conv_1(x)))

        return x


class linear_block_1(nn.Module):

    def __init__(self,in_channels,out_channels):

        super(linear_block_1,self).__init__()

        self.fc = (nn.Linear(in_channels,out_channels))
        self.bn = nn.BatchNorm1d(out_channels)
        self.lrelu = nn.LeakyReLU(negative_slope = 0.2)

    def forward(self,x):

        x = self.fc(x)
        x = x.permute(0,2,1)
        x = self.lrelu(self.bn(x))

        x = x.permute(0,2,1)
        
        return x


class linear_block(nn.Module):

    def __init__(self,in_channels,out_channels):

        super(linear_block,self).__init__()

        self.fc = (nn.Linear(in_channels,out_channels))
        self.bn = nn.BatchNorm1d(out_channels)
        self.lrelu = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

    def forward(self,x):

        x  = self.lrelu(self.bn(self.fc(x)))

        return x


class linear_block_2(nn.Module):

    def __init__(self,in_channels,out_channels):

        super(linear_block_2,self).__init__()

        self.fc = (nn.Linear(in_channels,out_channels))
        # self.bn = nn.BatchNorm1d(out_channels)
        # self.lrelu = nn.LeakyReLU(negative_slope = 0.2)
        self.lrelu = nn.LeakyReLU(negative_slope = 0.2,inplace = True)


    def forward(self,x):

        x  = self.lrelu((self.fc(x)))

        return x

class ConditionalBatchNorm2d(nn.Module):
  def __init__(self, num_features,cond_channels):
    super().__init__()
    self.num_features = num_features
    # self.bn = nn.LayerNorm([num_features,ln_val,ln_val], elementwise_affine=False)
    self.bn = nn.BatchNorm2d(num_features,affine = False)
    # self.shift = conv_block('conv',1024,num_features,(1,1),1,0,True,True,'ReLu')
    # self.scale = conv_block('conv',1024,num_features,(1,1),1,0,True,True,'ReLu')

    self.shift = nn.Conv2d(cond_channels,num_features,(1,1),1,0)
    self.scale = nn.Conv2d(cond_channels,num_features,(1,1),1,0)

    self.sh1 = nn.Parameter(torch.zeros(1,num_features,1,1))
    self.sc1 = nn.Parameter(torch.zeros(1,num_features,1,1))
    
    # self.scale = linear_block(1024,num_features)
    # self.shift = linear_block(1024,num_features)

  def forward(self, x,y):
    out = self.bn(x)

    shift_val = self.shift(y)
    scale_val = self.scale(y)
    out = (scale_val + self.sc1) * out  + (shift_val * self.sh1)  
    
    return out

class conv_res_block(nn.Module):

    def __init__(self,block_type,in_channels,out_channels,kernel_size,strides,padding,batch_norm,spectral_norm_val,activation):

        super(conv_res_block,self).__init__()

        self.block_type = block_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.batch_norm = batch_norm
        self.spectral_norm_val = spectral_norm_val
        self.activation = activation

        self.block_1 = conv_block(self.block_type,self.in_channels,self.out_channels,self.kernel_size,
                                    self.strides,self.padding,self.batch_norm,self.spectral_norm_val,self.activation)

        self.block_2 = conv_block(self.block_type,self.in_channels,self.out_channels,self.kernel_size,
                                    self.strides,self.padding,self.batch_norm,self.spectral_norm_val,self.activation)

    def forward(self,x):

        x1 = x
        x = self.block_1(x)
        x = self.block_2(x)

        x = x1 + x

        return x

class NLB(nn.Module):

    def __init__(self,in_channels,size):

        super().__init__()

        self.in_channels = in_channels
        self.size = size 

        self.q = nn.Conv2d(in_channels,in_channels,(1,1),1,0)
        self.k = nn.Conv2d(in_channels,in_channels,(1,1),1,0)
        self.v = nn.Conv2d(in_channels,in_channels,(1,1),1,0)
        self.o = nn.Conv2d(in_channels,in_channels,(1,1),1,0)

        self.softmax = nn.Softmax(dim = -1)

    def forward(self,x):

        b,c,h,w = x.shape

        Q = self.q(x)
        K = self.k(x)
        V = self.v(x)

        Q = torch.reshape(Q,(-1,h*w,self.in_channels))
        K = torch.reshape(K,(-1,self.in_channels,h*w))
        V = torch.reshape(V,(-1,h*w,self.in_channels))

        C = torch.bmm(Q,K)
        C = self.softmax(C) 

        O = torch.bmm(C,V)
        O = torch.reshape(O,[b,c,h,w])
        O = self.o(O)

        x = x+O

        return x

class conv_res_block_ln(nn.Module):

    def __init__(self,block_type,in_channels,out_channels,kernel_size,strides,padding,batch_norm,spectral_norm_val,activation,ln_val):

        super(conv_res_block_ln,self).__init__()

        self.block_type = block_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.batch_norm = batch_norm
        self.spectral_norm_val = spectral_norm_val
        self.activation = activation

        self.block_1 = conv_block_ln(self.block_type,self.in_channels,self.out_channels,self.kernel_size,
                                    self.strides,self.padding,self.batch_norm,self.spectral_norm_val,self.activation,ln_val)

        self.block_2 = conv_block_ln(self.block_type,self.in_channels,self.out_channels,self.kernel_size,
                                    self.strides,self.padding,self.batch_norm,self.spectral_norm_val,self.activation,ln_val)

    def forward(self,x):

        x1 = x
        x = self.block_1(x)
        x = self.block_2(x)

        x = x1 + x

        return x

class conv_res_block_CBN(nn.Module):

    def __init__(self,block_type,in_channels,out_channels,kernel_size,strides,padding,batch_norm,spectral_norm_val,activation,ln_val):

        super().__init__()

        self.block_type = block_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.batch_norm = batch_norm
        self.spectral_norm_val = spectral_norm_val
        self.activation = activation

        self.block_1 = conv_block_CBN(self.block_type,self.in_channels,self.out_channels,self.kernel_size,
                                    self.strides,self.padding,self.batch_norm,self.spectral_norm_val,self.activation,ln_val)

        self.block_2 = conv_block_CBN(self.block_type,self.in_channels,self.out_channels,self.kernel_size,
                                    self.strides,self.padding,self.batch_norm,self.spectral_norm_val,self.activation,ln_val)

    def forward(self,x,y):

        x1 = x
        x = self.block_1(x,y)
        x = self.block_2(x,y)

        x = x1 + x

        return x


class conv_block_CBN_upsample(nn.Module):

    def __init__(self,in_channels,out_channels,kernel_size,strides,padding):

        super().__init__()


        self.conv_1 = (nn.Conv2d(in_channels,out_channels,kernel_size,strides,padding))
        self.bn_1 = ConditionalBatchNorm2d(in_channels)
        self.activation_fun = nn.LeakyReLU(negative_slope = 0.2)

    def forward(self,x,y):

        x = self.activation_fun(self.bn_1(x,y))
        x = F.interpolate(x,[x.shape[2] * 2,x.shape[2] * 2])
        x = self.conv_1(x)

        return x


class conv_block_simple(nn.Module):

    def __init__(self,in_channels,out_channels,kernel_size,strides,padding):

        super().__init__()

        self.bn = nn.BatchNorm2d(in_channels)
        self.lrelu = nn.LeakyReLU(negative_slope = 0.2,inplace = True)
        self.conv = nn.Conv2d(in_channels,out_channels,kernel_size,strides,padding)

    def forward(self,x):

        x = self.conv(self.lrelu(self.bn(x)))

        return x

# class conv_block_CBN(nn.Module):

#     def __init__(self,in_channels,out_channels,kernel_size,strides,padding):

#         super().__init__()


#         self.conv_1 = (nn.Conv2d(in_channels,out_channels,kernel_size,strides,padding))
#         self.bn_1 = ConditionalBatchNorm2d(in_channels)
#         self.activation_fun = nn.LeakyReLU(negative_slope = 0.2)

#     def forward(self,x,y):

#         x = self.conv_1(self.activation_fun(self.bn_1(x,y)))

#         return x




class conv_res_block_CBN_up(nn.Module):

    def __init__(self,in_channels,out_channels,kernel_size,strides,padding):

        super().__init__()

        self.block_1 = conv_block_CBN_upsample(in_channels,out_channels,kernel_size,strides,padding)
        self.block_2 = conv_block_CBN(out_channels,out_channels,kernel_size,strides,padding)

        self.linear = nn.Conv2d(in_channels,out_channels,(1,1),1,0)

    def forward(self,x,y):

        x1 = self.linear(F.interpolate(x,[x.shape[2] * 2,x.shape[2] * 2]))

        x = self.block_2(self.block_1(x,y),y)

        x = x+x1

        return x



class conv_res_block_CBN_down_simple(nn.Module):

    def __init__(self,in_channels,out_channels,kernel_size,strides,padding,ln_val):

        super().__init__()

        self.block_1 = conv_block_ln('conv',in_channels,out_channels,(3,3),1,1,True,False,'LeakyReLu',ln_val)
        self.block_2 = conv_block_ln('conv',out_channels,out_channels,(3,3),1,1,True,False,'LeakyReLu',ln_val)

        self.linear = nn.Conv2d(in_channels,out_channels,(1,1),1,0)
        self.pool_1 = nn.AvgPool2d((2,2),2)
        self.pool_2 = nn.AvgPool2d((2,2),2)


    def forward(self,x):

        x1 = self.linear(self.pool_1(x))

        x = self.block_2(self.block_1(x))
        x = self.pool_2(x)

        x = x+x1

        return x


# class conv_res_block(nn.Module):

#     def __init__(self,in_channels,out_channels,kernel_size,strides,padding):

#         super(conv_res_block,self).__init__()

#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.kernel_size = kernel_size
#         self.strides = strides
#         self.padding = padding
        
#         self.block_1 = conv_block_bn(self.in_channels,self.out_channels,self.kernel_size,self.strides,self.padding)
#         self.block_2 = conv_block_bn(self.out_channels,self.out_channels,self.kernel_size,self.strides,self.padding)


#     def forward(self,x):

#         x1 = x
#         x = self.block_1(x)
#         x = self.block_2(x)

#         x = x1+x
#         return x


# class convtranspose_res_block(nn.Module):

#     def __init__(self,in_channels,out_channels,kernel_size,strides,padding):

#         super(convtranspose_res_block,self).__init__()

#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.kernel_size = kernel_size
#         self.strides = strides
#         self.padding = padding
        
#         self.block_1 = conv_transpose_block(self.in_channels,self.out_channels,self.kernel_size,self.strides,self.padding)
#         self.block_2 = conv_transpose_block(self.out_channels,self.out_channels,self.kernel_size,self.strides,self.padding)


#     def forward(self,x):

#         x1 = x
#         x = self.block_1(x)
#         x = self.block_2(x)

#         x = x1+x
#         return x


class upsample_layer(nn.Module):

    def __init__(self,in_channels,out_channels,kernel_size,strides,padding,scale):

        super(upsample_layer,self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.scale = scale

        self.block_1 = (conv_block('conv',self.in_channels,self.out_channels,
                                    self.kernel_size,self.strides,self.padding,True,False,'LeakyReLU'))

    def forward(self,x):

        x = self.block_1(F.interpolate(x,scale_factor=self.scale))

        return x
