import torch
import torch.nn as nn
import torch.nn.functional as F 
from .blocks import *
from .attention import *


device = 'cuda:0'

class CA_NET(nn.Module):

    def __init__(self):
        super().__init__() 

        self.m_v = linear_block(512,512)
        self.m_v_1 = linear_block(512,512)
        # self.r1 = nn.ReLU(inplace = True)
        # self.m_v_1 = nn.Linear(512,512)

        self.m_v_words = linear_block_2(512,512)
        self.m_v_words_1 = nn.Linear(512,256)
        self.r2 = nn.ReLU(inplace = True)

        # self.m_v_1 = linear_block(512+128,512)
        
    def forward(self,vec_1,text_1):

        device_val = vec_1.get_device()
        device_in = 'cuda:'+str(device_val)

        noise_vec_1 = torch.randn((vec_1.shape[0],256),device = device_in)
        noise_vec_2 = torch.randn((vec_1.shape[0],256),device = device_in)

        # main_output = torch.cat((vec_g,vec_d),1)
        main_output_1 = self.m_v(vec_1)
        main_output_1 = self.m_v_1(main_output_1)
        # main_output_1 = self.r1(main_output_1)
        mu_1 = main_output_1[:,:256]
        var_1 = main_output_1[:,256:]
        std = var_1.mul(0.5).exp_()
        vec_val_1 = mu_1 + std * noise_vec_1
        vec_val_2 = mu_1 + std * noise_vec_2
        
        # noise_word = torch.randn((vec_g.shape[0],text_d.shape[1],512),device = device)

        # main_output_word = torch.cat((text_g,text_d),2)
        main_output_word_1 = self.m_v_words(text_1)
        main_output_word_1 = self.m_v_words_1(main_output_word_1)
        main_output_word_1 = self.r2(main_output_word_1)

        return vec_val_1,vec_val_2,main_output_word_1,mu_1,var_1

class Affine_block(nn.Module):

    def __init__(self,out_channels):
        super().__init__()

        self.l1_g = conv_block('conv',256,256,(1,1),1,0,False,True,'LeakyReLu')
        self.l2_g = nn.Conv2d(256,out_channels,(1,1),1,0)

        self.l1_b = conv_block('conv',256,256,(1,1),1,0,False,True,'LeakyReLu')
        self.l2_b = nn.Conv2d(256,out_channels,(1,1),1,0)

        self.l3_g = conv_block('conv',256,256,(1,1),1,0,False,True,'LeakyReLu')
        self.l4_g = nn.Conv2d(256,out_channels,(1,1),1,0)

        self.l3_b = conv_block('conv',256,256,(1,1),1,0,False,True,'LeakyReLu')
        self.l4_b = nn.Conv2d(256,out_channels,(1,1),1,0)

        self.bn = nn.BatchNorm2d(out_channels,affine = False)
        self.relu = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

    def forward(self,x,mask,vec_1,vec_2):

        x = self.bn(x)

        gamma_1 = self.l2_g(self.l1_g(vec_1))
        beta_1 = self.l2_b(self.l1_b(vec_1))

        gamma_2 = self.l4_g(self.l3_g(vec_2))
        beta_2 = self.l4_b(self.l3_b(vec_2))


        weight = gamma_1 * mask + gamma_2 * (1-mask) + 1
        bias = beta_1  * mask + beta_2 * (1-mask)

        x = x * weight + bias

        x = self.relu(x)

        return x


class SSA(nn.Module):

    def __init__(self,in_channels,out_channels):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        if(in_channels != out_channels):
            self.sc = nn.Conv2d(in_channels,out_channels,(1,1),1,0)

        self.a1 = Affine_block(out_channels)
        self.c1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)

        self.a2 = Affine_block(out_channels)
        self.c2 = nn.Conv2d(out_channels,out_channels,(3,3),1,1)

        self.scale_1 = nn.Parameter(torch.zeros([1,in_channels,1,1]))
        self.scale_2 = nn.Parameter(torch.zeros([1,out_channels,1,1]))

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self,x,vec_1,vec_2,f_mask):

        device_val = x.get_device()
        device_in = 'cuda:'+str(device_val)
        
        noise = torch.randn([x.shape[0],1,x.shape[2],x.shape[3]],device = device_in)
        noise = noise * self.scale_1
        x = x + noise

        x = self.c1(x)
        x = self.a1(x,f_mask,vec_1,vec_2)
        
        noise = torch.randn([x.shape[0],1,x.shape[2],x.shape[3]],device = device_in)
        noise = noise * self.scale_2
        x = x + noise

        x = self.c2(x)
        x = self.a2(x,f_mask,vec_1,vec_2)

        return x

class comb_0(nn.Module):

    def __init__(self,in_channels,out_channels,size):

        super().__init__()

        self.out_channels = out_channels

        self.scale_1 = nn.Parameter(torch.zeros([1,in_channels,1,1]))
        self.scale_2 = nn.Parameter(torch.zeros([1,out_channels,1,1]))

        self.layer_1 = conv_block_CBN('conv',in_channels,out_channels,(3,3),1,1,True,True,'LeakyReLu',512)
        self.layer_2 = conv_block_CBN('conv',out_channels,out_channels,(3,3),1,1,True,True,'LeakyReLu',512)
        
    def forward(self,x,y):

        x1 = x

        device_val = x.get_device()
        device_in = 'cuda:'+str(device_val)

        noise = torch.randn([x.shape[0],1,x.shape[2],x.shape[3]],device = device_in)
        noise = noise * self.scale_1
        x = x + noise
        x = self.layer_1(x,y)
        
        noise = torch.randn([x.shape[0],1,x.shape[2],x.shape[3]],device = device_in)
        noise = noise * self.scale_2
        x = x + noise
        x = self.layer_2(x,y)

        x = x + x1

        return x

class comb_1(nn.Module):

    def __init__(self,in_channels,out_channels,size):

        super().__init__()

        self.u1 = nn.Upsample(scale_factor = 2,mode='bilinear', align_corners=False)

        self.out_channels = out_channels

        self.l1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)

        self.scale_1 = nn.Parameter(torch.zeros([1,in_channels,1,1]))
        self.scale_2 = nn.Parameter(torch.zeros([1,out_channels,1,1]))

        self.layer_1 = conv_block_CBN('conv',in_channels,out_channels,(3,3),1,1,True,True,'LeakyReLu',512)
        self.layer_2 = conv_block_CBN('conv',out_channels,out_channels,(3,3),1,1,True,True,'LeakyReLu',512)
        
    def forward(self,x,y):

        x = self.u1(x)

        x1 = self.l1(x)
        # x1 = x[:,:self.out_channels,:,:]

        device_val = x.get_device()
        device_in = 'cuda:'+str(device_val)

        noise = torch.randn([x.shape[0],1,x.shape[2],x.shape[3]],device = device_in)
        noise = noise * self.scale_1
        x = x + noise
        x = self.layer_1(x,y)
        
        noise = torch.randn([x.shape[0],1,x.shape[2],x.shape[3]],device = device_in)
        noise = noise * self.scale_2
        x = x + noise
        x = self.layer_2(x,y)

        x = x + x1

        return x

class comb_2(nn.Module):

    def __init__(self,in_channels,out_channels,size):

        super().__init__() 

        self.u1 = nn.Upsample(scale_factor = 2,mode='bilinear', align_corners=False)
        
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.cosam = Cosam(self.in_channels,size)
        
        if(self.in_channels != self.out_channels):
            self.l1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)

        self.layer_1 = SSA(in_channels,out_channels)

    def forward(self,x,y,y1,y2,text,fg):

        fg = F.interpolate(fg,[x.shape[2],x.shape[3]],mode = 'bilinear')

        if(self.in_channels != self.out_channels):
            x1 = self.l1(x)
        else:
            x1 = x

        x = self.layer_1(x,y1,y2,fg)

        x = x + x1

        x = self.u1(x)
        
        return x

class comb_3(nn.Module):

    def __init__(self,in_channels,out_channels,size):

        super().__init__() 

        self.u1 = nn.Upsample(scale_factor = 2,mode='bilinear', align_corners=False)
        # self.l1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)
        self.out_channels = out_channels

        self.layer_1 = DM_Block(in_channels,out_channels,size,256,20) 
        self.layer_2 = DM_Block(out_channels,out_channels,size,256,20)
        
    def forward(self,x,y,text,fg):

        # x = self.u1(x)

        fg = F.interpolate(fg,[x.shape[2],x.shape[3]],mode = 'bilinear')

        # x1 = self.l1(x)
        x1 = x[:,:self.out_channels,:,:]

        x = self.layer_1(x,text,y)
        x = self.layer_2(x,text,y)

        x = x + x1
        
        return x

class comb_4(nn.Module):

    def __init__(self,in_channels,out_channels,size):

        super().__init__() 

        self.in_channels = in_channels
        self.out_channels = out_channels
        
        if(self.in_channels != self.out_channels):
            self.l1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)

        self.layer_0 = DM_Block(in_channels,in_channels,size,256,20)
        self.layer_1 = SSA(in_channels,out_channels)

    def forward(self,x,y,y1,y2,text,fg):


        fg = F.interpolate(fg,[x.shape[2],x.shape[3]],mode = 'bilinear')

        if(self.in_channels != self.out_channels):
            x1 = self.l1(x)
        else:
            x1 = x

        x = self.layer_0(x,text,y,fg)
        x = self.layer_1(x,y1,y2,fg)

        x = x + x1
        
        return x

class comb_5(nn.Module):

    def __init__(self,in_channels,out_channels,size):

        super().__init__() 
        self.u1 = nn.Upsample(scale_factor = 2,mode='bilinear', align_corners=False)

        self.in_channels = in_channels
        self.out_channels = out_channels
        
        if(self.in_channels != self.out_channels):
            self.l1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)

        self.layer_0 = DM_Block(in_channels,in_channels,size,256,20)
        self.layer_1 = SSA(in_channels,out_channels)

    def forward(self,x,y,y1,y2,text,fg):


        fg = F.interpolate(fg,[x.shape[2],x.shape[3]],mode = 'bilinear')

        if(self.in_channels != self.out_channels):
            x1 = self.l1(x)
        else:
            x1 = x

        x = self.layer_0(x,text,y,fg)
        x = self.layer_1(x,y1,y2,fg)

        x = x + x1

        x = self.u1(x)
        
        return x

class comb_6(nn.Module):

    def __init__(self,in_channels,out_channels,size):

        super().__init__() 
        self.u1 = nn.Upsample(scale_factor = 2,mode='bilinear', align_corners=False)

        self.in_channels = in_channels
        self.out_channels = out_channels
        
        if(self.in_channels != self.out_channels):
            self.l1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)

        self.layer_0 = DM_Block(in_channels,in_channels,size,256,20)
        self.layer_1 = SSA(in_channels,out_channels)

    def forward(self,x,y,y1,y2,text,fg):


        fg = F.interpolate(fg,[x.shape[2],x.shape[3]],mode = 'bilinear')

        if(self.in_channels != self.out_channels):
            x1 = self.l1(x)
        else:
            x1 = x

        x = self.layer_0(x,text,y,fg)
        x = self.layer_1(x,y1,y2,fg)

        x = x + x1
        
        return x

def Normalize(in_channels,num_groups_val = 32):
    return torch.nn.GroupNorm(num_groups=num_groups_val, num_channels=in_channels, eps=1e-6, affine=True)

class AttnBlock_Conv(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)


    def forward(self, x):
        h_ = x

        # h_ = h_.permute(0,2,1)
        # print(h_.shape)
        h_ = self.norm(h_)
        # h_ = h_.permute(0,2,1)

        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b,c,h,w = q.shape
        q = q.reshape(b,c,h*w)
        q = q.permute(0,2,1)   # b,hw,c
        k = k.reshape(b,c,h*w) # b,c,hw
        w_ = torch.bmm(q,k)     # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = v.reshape(b,c,h*w)
        w_ = w_.permute(0,2,1)   # b,hw,hw (first hw of k, second of q)
        h_ = torch.bmm(v,w_)     # b, c,hw (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]
        h_ = h_.reshape(b,c,h,w)

        h_ = self.proj_out(h_)

        return x+h_


class AttnBlock_word(nn.Module):
    def __init__(self, in_channels,num_groups = 32):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels,num_groups)
        self.q = nn.Linear(in_channels,in_channels)
        self.k = nn.Linear(in_channels,in_channels)
        self.v = nn.Linear(in_channels,in_channels)
        
        self.proj_out = nn.Linear(in_channels,in_channels)

        self.ReLu = nn.ReLU(inplace = True)

        self.scale = nn.Parameter(torch.zeros([1,1,in_channels]))

    def forward(self, x):
        h_ = x

        device_val = x.get_device()
        device_in = 'cuda:'+str(device_val)

        noise = torch.randn([x.shape[0],x.shape[1],1],device = device_in)
        noise = noise * self.scale
        h_ = h_ + noise

        h_ = h_.permute(0,2,1)
        # print(h_.shape)
        h_ = self.norm(h_)
        h_ = h_.permute(0,2,1)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b,s,c = q.shape
        k = k.permute(0,2,1)        #b,c,s

        w_ = torch.bmm(q,k)     # b,s,s    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        w_ = w_.permute(0,2,1)   # b,s,s (first hw of k, second of q)
        h_ = torch.bmm(w_,v)     # b, c,s (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]

        h_ = self.proj_out(h_)

        h_ = self.ReLu(h_)

        val = x + h_

        return val

class AttnBlock_resample(nn.Module):

    def __init__(self,in_channels,out_channels,in_size,out_size,num_groups=32):

        super().__init__()

        self.a1 = AttnBlock_word(in_channels,num_groups)
        self.a2 = AttnBlock_word(in_channels,num_groups)

        self.out_channels = out_channels
        self.out_size = out_size

        # val = out_channels 

        self.val = int((in_channels * in_size) / out_size)

        self.l1 = nn.Linear(self.val,out_channels)

    def forward(self,x,start = False):

        x1 = x.clone()

        x = self.a2(self.a1(x))

        x = x + x1


        if(start == True):
            x = x[:,:,:self.out_channels]
        
        else:
            x = x.reshape([-1,self.out_size,self.val])
            # print(x.shape)
            x = self.l1(x)

        return x

class Cosam(nn.Module):

    def __init__(self,in_channels,size,big = True):

        super().__init__()

        self.in_channels = in_channels
        self.size = size
        self.big = big

        self.eps = 1e-8

        if(self.big == False):
            self.l1 = nn.Linear(size*size,128)

        # self.l1 = nn.Conv2d(512,64,(1,1),1,0)
        if(self.big == False):
            self.spatial_mask_summary = conv_block_CBN('conv',128,128,(1,1),1,0,True,True,'ReLu',512)
        else:
            self.spatial_mask_summary = conv_block_CBN('conv',size*size,128,(1,1),1,0,True,True,'ReLu',512)

        self.l2 = nn.Conv2d(128,1,(1,1),1,0)

    def forward(self,x1,x2,vec):

        print(x1.shape)
        print(x2.shape)

        x1 = x1 - torch.mean(x1, dim=1, keepdim=True)
        x1 = x1 / (torch.std(x1, dim=1, keepdim=True) + self.eps)

        x1 = x1.view([-1,self.in_channels,self.size**2])
        x2 = x2.view([-1,self.in_channels,self.size**2])
        if(self.big == False):
            x2 = self.l1(x2)
        x2 = x2.permute([0,2,1])

        x_c = torch.bmm(x2,x1)

        if(self.big == False):
            x_c = x_c.view([-1,128,self.size,self.size])
        else:
            x_c = x_c.view([-1,self.size*self.size,self.size,self.size])

        vec = vec.view([-1,256+256,1,1])

        x_c = self.spatial_mask_summary(x_c,vec)
        x_c = self.l2(x_c).sigmoid()

        return x_c

class Generator(nn.Module):

    def __init__(self):

        super(Generator,self).__init__()

        self.pos_embedding = nn.Parameter(torch.zeros(1, 18+2, 256))

        self.layer_0_word = AttnBlock_resample(256,256,20,20)
        self.layer_1_word = AttnBlock_resample(256,256,20,32)
        self.layer_2_word = AttnBlock_resample(256,256,32,64)
        self.layer_3_word = AttnBlock_resample(256,256,64,128)
        self.layer_4_word = AttnBlock_resample(256,256,128,256)

        self.layer_5 = comb_0(256,256,16)
        self.cosam_1 = Cosam(256,16)

        self.layer_6 = comb_2(256,256,16)
        self.cosam_2 = Cosam(256,32)
        
        self.layer_7 = comb_4(256,128,32)
        
        self.cosam_3 = Cosam(128,32)
        self.layer_8 = comb_5(128,128,32)

        self.cosam_4 = Cosam(128,64,big = False)
        self.layer_9 = comb_5(128,64,64)

        self.cosam_5 = Cosam(64,128,big = False)
        self.layer_10 = comb_6(64,64,128)
        
        self.layer_final_1 = conv_block_CBN('conv',64,64,(3,3),1,1,True,True,'ReLu',512)
        self.layer_final_2 = nn.Conv2d(64,3,(3,3),1,1)

    def forward(self,vec_val_1,vec_val_2,text,noise_1,noise_2,train = True):

        vec_1 = vec_val_1.view(-1,256,1,1)
        vec_2 = vec_val_2.view(-1,256,1,1)

        noise_1 =  noise_1.view([-1,256,1,1])
        noise_2 =  noise_2.view([-1,256,1,1])

        vec_1 = torch.cat((vec_1,noise_1),dim = 1)
        vec_2 = torch.cat((vec_2,noise_2),dim = 1)

        vec_val_1 = vec_val_1.view([-1,1,256])
        vec_val_2 = vec_val_2.view([-1,1,256])
        noise_1 = noise_1.view([-1,1,256])
        noise_2 = noise_2.view([-1,1,256])
        
        text_1 = torch.cat((noise_1,vec_val_1,text),dim = 1)
        text_2 = torch.cat((noise_2,vec_val_2,text),dim = 1)

        text_2 = text_2 + self.pos_embedding
        text_1 = text_1 + self.pos_embedding

        noise_1 = noise_1.view([-1,256,1,1])
        noise_2 = noise_2.view([-1,256,1,1])
        vec_val_1 = vec_val_1.view([-1,256,1,1])
        vec_val_2 = vec_val_1.view([-1,256,1,1])

        x1 = self.layer_0_word(text_1)
        x1 = self.layer_1_word(x1)
        x1 = self.layer_2_word(x1)
        x1 = self.layer_3_word(x1)
        x1 = self.layer_4_word(x1)

        x2 = self.layer_0_word(text_2)
        x2 = self.layer_1_word(x2)
        x2 = self.layer_2_word(x2)
        x2 = self.layer_3_word(x2)
        x2 = self.layer_4_word(x2)

        x1 = x1.reshape([-1,256,16,16])
        x2 = x2.reshape([-1,256,16,16])

        x1 = self.layer_5(x1,vec_1)
        x2 = self.layer_5(x2,vec_2)
        x1_c_1 = self.cosam_1(x1,x2,vec_1)
        x2_c = self.cosam_1(x2,x1,vec_2)

        x1 = self.layer_6(x1,vec_1,vec_val_1,noise_1,text_1,x1_c_1) 
        x2 = self.layer_6(x2,vec_2,vec_val_2,noise_2,text_2,x2_c)
        x1_c_1 = self.cosam_2(x1,x2,vec_1)
        x2_c = self.cosam_2(x2,x1,vec_2)

        x1 = self.layer_7(x1,vec_1,vec_val_1,noise_1,text_1,x1_c_1)
        x2 = self.layer_7(x2,vec_2,vec_val_2,noise_2,text_2,x2_c)
        x1_c_1 = self.cosam_3(x1,x2,vec_1)
        x2_c = self.cosam_3(x2,x1,vec_2)
        
        x1 = self.layer_8(x1,vec_1,vec_val_1,noise_1,text_1,x1_c_1)
        x2 = self.layer_8(x2,vec_2,vec_val_2,noise_2,text_2,x2_c) 
        x1_c_2 = self.cosam_4(x1,x2,vec_1)
        x2_c = self.cosam_4(x2,x1,vec_2)

        x1 = self.layer_9(x1,vec_1,vec_val_1,noise_1,text_1,x1_c_2)
        x2 = self.layer_9(x2,vec_2,vec_val_2,noise_2,text_2,x2_c)

        x1_c_3 = self.cosam_5(x1,x2,vec_1)
        x2_c = self.cosam_5(x2,x1,vec_2)

        x1 = self.layer_10(x1,vec_1,vec_val_1,noise_1,text_1,x1_c_3)
        x2 = self.layer_10(x2,vec_2,vec_val_2,noise_2,text_2,x2_c)
        
        x1 = self.layer_final_1(x1,vec_1)
        g2_1 = torch.tanh(self.layer_final_2(x1))

        # if(train == False):
        #     # x2 = self.layer_10(x2,vec_2,vec_val_2,noise_2,text_2,x2_c) 
        x2 = self.layer_final_1(x2,vec_2)
        g2_2 = torch.tanh(self.layer_final_2(x2))

        # else:
        #     g2_2 = x2

        return g2_1,g2_2,x1_c_3,x2_c,x1_c_2,x1_c_3,x1_c_3
