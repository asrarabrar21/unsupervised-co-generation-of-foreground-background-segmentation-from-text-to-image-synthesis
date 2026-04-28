import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import *
import torchvision.models as models
device = 'cuda:1'

class vgg_net(nn.Module):

    def __init__(self,first,last):

        super(vgg_net,self).__init__()

        net = models.vgg11(pretrained=True)


        layers = net.features[first:last].children()

        self.features = nn.Sequential(*layers)

    def forward(self,x):

        x = self.features(x)

        return x


class vgg_net_16(nn.Module):

    def __init__(self,first,last):

        super().__init__()

        net = models.vgg16(pretrained=True)


        layers = net.features[first:last].children()

        self.features = nn.Sequential(*layers)

    def forward(self,x):

        x = self.features(x)

        return x

class vgg_gan_loss_seq_3(nn.Module):

    def __init__(self,num_layers,final_length,channels,word_dim):

        super(vgg_gan_loss_seq_3,self).__init__()

        self.num_layers = num_layers
        self.final_length = final_length
        self.channels = channels
        self.word_dim = word_dim
        # self.word_proj = nn.Linear(word_dim,channels)

        layers = []
        for i in range(self.num_layers):
            layers.append(conv_block('conv',self.channels,self.channels,(4,4),2,1,False,True,'LeakyReLu'))

        self.conv_layer = nn.Sequential(*layers)
        self.conv_block_1 = conv_block('conv',self.channels,word_dim,(3,3),1,1,False,True,'LeakyReLu')
        self.conv_block_2 = conv_block('conv',self.channels,word_dim,(3,3),1,1,False,True,'LeakyReLu')

    def forward(self,x):

        x = self.conv_layer(x)
        x1 = self.conv_block_1(x)
        x2 = self.conv_block_2(x)

        return x1,x2


class pool_features(nn.Module):

    def __init__(self,in_channels,in_size):

        super(pool_features,self).__init__()

        val = int(in_size/4)

        self.pool = nn.AvgPool2d(val,val)
        self.l1 = nn.Conv2d(in_channels,64,(1,1),1,0)

    def forward(self,x):

        x = self.l1(self.pool(x))

        return x

class vgg_loss_combine(nn.Module):

    def __init__(self):

        super(vgg_loss_combine,self).__init__()

        self.final_length = 4

        self.red_1 = conv_res_block('conv',512,512,(3,3),1,1,False,True,'LeakyReLu')
        # self.red_2 = conv_res_block('conv',512+512,512+512,(3,3),1,1,False,True,'ReLu')

        self.final = nn.Linear(512+1,1)        
        self.softmax = nn.Softmax(dim = 1)


    def forward(self,x,vec,text):

        x = self.red_1(x)
        x_mean = x.mean(-1).mean(-1)
        x1 = x.std(dim = 0).mean()
        x1 = x1.expand(x.shape[0],1,x.shape[2],x.shape[3])
        x = torch.cat((x1,x),dim = 1)
        x = x.mean(-1).mean(-1)
        x1 = self.final(x)

        return x1,x_mean

class vgg_loss_combine_1x1(nn.Module):

    def __init__(self):

        super().__init__()

        self.final_length = 4

        self.red_1 = conv_res_block('conv',256,256,(1,1),1,0,False,True,'LeakyReLu')
        # self.red_2 = conv_res_block('conv',512+512,512+512,(3,3),1,1,False,True,'ReLu')

        self.final = nn.Conv2d(256+1,1,(1,1),1,0)        


    def forward(self,x,vec,text):

        x = self.red_1(x)
        x_mean = x.mean(-1).mean(-1)
        x1 = x.std(dim = 0).mean()
        x1 = x1.expand(x.shape[0],1,x.shape[2],x.shape[3])
        x = torch.cat((x1,x),dim = 1)
        # x = x.mean(-1).mean(-1)
        x1 = self.final(x)

        return x1,x_mean

class vgg_loss_combine_1x1_cond(nn.Module):

    def __init__(self):

        super().__init__()

        self.final_length = 4

        self.red_1 = conv_res_block('conv',256,256,(1,1),1,0,False,True,'LeakyReLu')
        # self.red_2 = conv_res_block('conv',512+512,512+512,(3,3),1,1,False,True,'ReLu')

        self.l1 = nn.Conv2d(512,256,(1,1),1,0)

    def forward(self,x,vec,text):

        x = self.red_1(x)

        vec = vec.view([-1,512,1,1])
        vec = self.l1(vec)

        x = x * vec
        x = x.sum(1)

        return x,vec

class get_vgg_features_plain(nn.Module):

    def __init__(self):

        super(get_vgg_features_plain,self).__init__()

        
        self.vgg_1 = vgg_net(0,5)
        self.vgg_2 = vgg_net(5,10)
        self.vgg_3 = vgg_net(10,15)
        self.vgg_4 = vgg_net(15,20)

    def forward(self,x):

        
        x1 = self.vgg_1(x)
        x2 = self.vgg_2(x1)
        x3 = self.vgg_3(x2)
        x4 = self.vgg_4(x3)

        return x1,x2,x3,x4




class get_vgg_features(nn.Module):

    def __init__(self):

        super(get_vgg_features,self).__init__()

        self.layer_1 = nn.Conv2d(4,3,(3,3),1,1)

        self.vgg_1 = vgg_net(0,6)
        self.vgg_2 = vgg_net(6,13)
        self.vgg_3 = vgg_net(13,23)
        self.vgg_4 = vgg_net(23,33)

    def forward(self,x,seg):

        x = torch.cat((x,seg),1)

        x = self.layer_1(x)

        x1 = self.vgg_1(x)
        x2 = self.vgg_2(x1)
        x3 = self.vgg_3(x2)
        x4 = self.vgg_4(x3)

        return x1,x2,x3,x4

class contrastive_img(nn.Module):

    def __init__(self):

        super().__init__()

        self.img_fake_1 = conv_block('conv',512,512,(3,3),1,1,False,True,'LeakyLeakyReLu')
        self.img_fake_2 = conv_block('conv',512,512,(4,4),1,0,False,True,'LeakyLeakyReLu')

        
    def forward(self,fake,real):

        fake = self.img_fake_2(self.img_fake_1(fake))
        real = self.img_fake_2(self.img_fake_1(real))

        fake = fake.view([-1,512])
        real = real.view([-1,512])

        real_norm = torch.norm(real,2,dim = 1,keepdim = True)
        fake_norm = torch.norm(fake,2,dim = 1,keepdim = True)

        scores = torch.mm(real,fake.transpose(0,1))
        norm = torch.mm(real_norm,fake_norm.transpose(0,1))

        scores = scores/norm.clamp(min=1e-8)

        return scores

class contrastive_loss_word(nn.Module):

    def __init__(self):

        super().__init__()

        # self.red_img = conv_res_block('conv',256,256,(3,3),1,1,False,True,'LeakyReLu')
        self.red_img_1 = nn.Conv2d(256,512,(1,1),1,0)

        self.l1 = nn.Linear(256,512)

        self.softmax = nn.Softmax(dim = -1)

    def cosine_similarity(self,x1, x2, dim=1, eps=1e-8):

        w12 = torch.sum(x1 * x2, dim)
        w1 = torch.norm(x1, 2, dim)
        w2 = torch.norm(x2, 2, dim)
        return (w12 / (w1 * w2).clamp(min=eps)).squeeze()


    def forward(self,img,words,cap_len):

        # img = self.red_img(img)
        img = self.red_img_1(img)
        # img = img.mean(-1).mean(-1)
        # img = self.l1(img)

        # words = self.l1(words)

        # img = self.red_img(img)
        
        img = img.view([-1,512,img.shape[2]**2])

        similarities = []
        in_size = img.shape[0]
        
        for i in range(in_size):
        
            #select the word
            w_len = cap_len[i]

            word = words[i, :w_len,].unsqueeze(0).contiguous()
            # w_len = w_len
            # repeat the word
            word = word.repeat(in_size, 1, 1)
            
            # calculate the attended region in image for each word
            c = torch.bmm(word,img)
            c = self.softmax(c)
            c = c.permute(0,2,1)
            b = torch.bmm(img,c)
            b = b.permute(0,2,1)
            
            # b is the size of batch_size * 18 * 512
        
            word = word.reshape(in_size * w_len, -1)
            b = b.reshape(in_size * w_len, -1)
            
            row_sim = self.cosine_similarity(word, b)
        
            row_sim = row_sim.view(in_size, w_len)

            row_sim.mul_(5).exp_()
            row_sim = row_sim.sum(dim=1, keepdim=True)
            row_sim = torch.log(row_sim)

            # row_sim = row_sim.sum(dim=1, keepdim=True)
        
            similarities.append(row_sim)

        similarities = torch.cat(similarities, 1)
        similarities = similarities * 10

        return similarities


class contrastive_loss_sent(nn.Module):

    def __init__(self):

        super().__init__()

        # self.red_img = conv_res_block('conv',512,512,(3,3),1,1,False,True,'LeakyReLu')
        # self.red_img_global = nn.Conv2d(512,512,(4,4),1,0)

        # self.red_img_global = nn.Linear(512,512)

        self.l1 = nn.Linear(512,512)
        self.a1 = nn.LeakyReLU(negative_slope = 0.2,inplace = True)
        self.l2 = nn.Linear(512,512)
        
    def forward(self,img_features,global_text):

        # img_features = self.red_img(img_features)
        # img_global = img_features.mean(-1).mean(-1)
        img_global = self.a1(self.l1(img_features))
        img_global = self.l2(img_global)
        # img_global = self.red_img_global(img_features)

        img_global = img_global.view([-1,512])

        img_global_norm = torch.norm(img_global,2,dim = 1,keepdim = True)
        global_text_norm = torch.norm(global_text,2,dim = 1,keepdim = True)

        scores = torch.mm(img_global,global_text.transpose(0,1))
        norm = torch.mm(img_global_norm,global_text_norm.transpose(0,1))

        scores = scores/norm.clamp(min=1e-8)* 5

        return scores,img_global

class contrastive_text(nn.Module):

    def __init__(self):

        super().__init__()

        self.c_sent = contrastive_loss_sent()
        self.c_word = contrastive_loss_word()

    def forward(self,img,img_word,sent,words,cap_len):

        score_1,f = self.c_sent(img,sent)
        score_2 = self.c_word(img_word,words,cap_len)
        # score_2 = 0

        return score_1,score_2,f

class c_img_whole(nn.Module):

    def __init__(self):

        super().__init__()

        self.loss_1 = contrastive_img()
        self.loss_2 = contrastive_img()

    def forward(self,r1,r2,f1,f2):

        score_64 = self.loss_1(f1,r1)
        score_128 = self.loss_2(f2,r2)

        return score_64,score_128


class disc_comb(nn.Module):

    def __init__(self,in_channels,out_channels):

        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.d1 = nn.AvgPool2d((2,2),2)

        # if(in_channels != out_channels):
        self.l1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)
        
        self.l2 = conv_block('conv',in_channels,out_channels,(3,3),1,1,False,True,'LeakyReLu')
        self.l3 = conv_block('conv',out_channels,out_channels,(3,3),1,1,False,True,'LeakyReLu')
        self.d2 = nn.AvgPool2d((2,2),2)

    def forward(self,x,downsample = True):

        # if(self.in_channels != self.out_channels):
        if(downsample == True):
            x1 = self.d1(self.l1(x))
        else:
            x1 = self.l1(x)

        if(downsample == True):
            x = self.d2(self.l3(self.l2(x)))
        else:
            x = (self.l3(self.l2(x)))

        x = x1 + x

        return x

class disc_comb_up(nn.Module):

    def __init__(self,in_channels,out_channels):

        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.u1 = nn.Upsample(scale_factor = 2,mode='bilinear', align_corners=False)

        # if(in_channels != out_channels):
        self.l1 = nn.Conv2d(in_channels,out_channels,(1,1),1,0)

        # self.gamma = nn.Parameter(torch.zeros(1))
        
        self.l2 = conv_block('conv',in_channels,out_channels,(3,3),1,1,False,True,'LeakyReLu')
        self.l3 = conv_block('conv',out_channels,out_channels,(3,3),1,1,False,True,'LeakyReLu')
        self.u2 = nn.Upsample(scale_factor = 2,mode='bilinear', align_corners=False)

    def forward(self,x):

        # if(self.in_channels != self.out_channels):
        x1 = self.u1(self.l1(x))
        # else:
        #     x1 = self.d1(x)

        x = (self.l3(self.u2(self.l2(x))))

        x = x1 + x

        # x = self.d1(x)

        return x

class Mask_Predictor_disc(nn.Module):

    def __init__(self,in_channels):

        super().__init__()

        self.c1 = nn.Conv2d(in_channels,in_channels,(1,1),1,0)
        self.a1 = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

        self.l1 = nn.Conv2d(in_channels,1,1,1,0)

        self.shift = nn.Conv2d(512,in_channels,(1,1),1,0)
        self.scale = nn.Conv2d(512,in_channels,(1,1),1,0)

    def forward(self,x,y,first = False):
        # y = y.view([-1,512,1,1])
        x = self.c1(x)
        shift_val = self.shift(y)
        scale_val = self.scale(y)
        # y = self.l1(y)
        x = (scale_val) * x  + (shift_val)
        x = self.a1(x)

        x = torch.sigmoid(self.l1(x))

        return x

class Affine_block_disc(nn.Module):

    def __init__(self,out_channels):
        super().__init__()

        self.l1_g = conv_block('conv',512,256,(1,1),1,0,False,True,'LeakyReLu')
        self.l2_g = nn.Conv2d(256,out_channels,(1,1),1,0)

        self.l1_b = conv_block('conv',512,256,(1,1),1,0,False,True,'LeakyReLu')
        self.l2_b = nn.Conv2d(256,out_channels,(1,1),1,0)

        self.relu = nn.LeakyReLU(negative_slope = 0.2,inplace = True)

    def forward(self,x,mask,vec):

        gamma_1 = self.l2_g(self.l1_g(vec))
        beta_1 = self.l2_b(self.l1_b(vec))

        weight = gamma_1 * mask + 1
        bias = beta_1  * mask 

        x = x * weight + bias

        x = self.relu(x)

        return x

class up_block_ndr(nn.Module):

    def __init__(self,in_channels,out_channels):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.u1 = nn.Upsample(scale_factor = 2,mode='bilinear', align_corners=False)

        self.m1 = Mask_Predictor_disc(in_channels)

        if(in_channels != out_channels):
            self.sc = nn.Conv2d(in_channels,out_channels,(1,1),1,0)

        self.a1 = Affine_block_disc(out_channels)
        self.c1 = nn.Conv2d(in_channels,out_channels,(3,3),1,1)

        self.a2 = Affine_block_disc(out_channels)
        self.c2 = nn.Conv2d(out_channels,out_channels,(3,3),1,1)

        self.scale_1 = nn.Parameter(torch.zeros([1,in_channels,1,1]))
        self.scale_2 = nn.Parameter(torch.zeros([1,out_channels,1,1]))

    def forward(self,x,vec):

        x = self.u1(x)

        vec = vec.view([-1,512,1,1])

        mask = self.m1(x,vec)

        if(self.in_channels!= self.out_channels):
            x1 = self.sc(x)
        else:
            x1 = x

        x = self.c1(x)
        x = self.a1(x,mask,vec)
        
        x = self.c2(x)
        x = self.a2(x,mask,vec)

        x = x + x1

        return x,mask

class VectorQuantizer(nn.Module):

    def __init__(self,tokens,embeddings_d,in_channels,out_channels):

        super().__init__()

        # This is defining tokens and embeddings
        self.tokens = tokens
        self.embeddings_d = embeddings_d
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.embeddings = nn.Embedding(self.tokens,self.embeddings_d)
        self.embeddings.weight.data.uniform_(-1/self.tokens, 1/self.tokens)

        self.transformer_encoder = nn.TransformerEncoderLayer(d_model=self.embeddings_d, nhead=8)
        self.transformer = nn.TransformerEncoder(self.transformer_encoder,2)

        self.l0 = nn.Conv2d(self.in_channels,self.embeddings_d,(1,1),1,0)
        self.l1 = nn.Conv2d(self.embeddings_d,self.out_channels,(1,1),1,0)

    def forward(self,x):

        x = self.l0(x)
        # The d in x must be same as d in tokenizer
        x = x.permute(0,2,3,1).contiguous()

        # I am reshaping this to match the shapes of tokens 
        x_flat = x.reshape(-1,self.embeddings_d)
        weight_val = self.embeddings.weight.T

        mul_val = torch.matmul(x_flat,weight_val)

        # This is the distance between the input and tokens
        distance = (torch.sum(x_flat**2,dim =1 ,keepdim = True)
                    +torch.sum(self.embeddings.weight**2,dim =1)
                    - 2 * mul_val)

        # This is making the indices
        encoding_indices = torch.argmin(distance,dim = 1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.tokens, device=device)
        # Puts the values of 1 in encodins in dimension 1 
        encodings.scatter_(1, encoding_indices, 1)

        quantized = torch.matmul(encodings,self.embeddings.weight).reshape([-1,self.in_channels,self.embeddings_d])

        x_flat = x_flat.reshape([-1,self.in_channels,self.embeddings_d])

        # print(quantized.shape)
        e_loss = F.mse_loss(quantized.detach(),x_flat)
        q_loss = F.mse_loss(quantized,x_flat.detach())
        loss = q_loss + 0.25 * e_loss

        # This should be after the transformer 
        # Kindoff prevents its working
        quantized = quantized.permute(1,0,2)
        quantized = self.transformer(quantized)
        quantized = quantized.permute(1,0,2)

        quantized = quantized.reshape(x.shape)

        # Define the loss values

        quantized = x +(quantized-x).detach()

        quantized = quantized.permute(0,3,1,2)

        quantized = self.l1(quantized)

        return quantized,loss

class vector_quant_2_stage(nn.Module):

    def __init__(self,tokens,embeddings_d):

        super().__init__()

        self.vq_t = VectorQuantizer(tokens,embeddings_d,256,256)
        self.vq_b = VectorQuantizer(tokens,embeddings_d,256,256)
        self.down = disc_comb(256,256)

    def forward(self,x):
        x1_t,loss_1 = self.vq_t(x)
        x1 = self.down(x1_t)
        x1_b,loss_2 = self.vq_b(x1)

        return x1_t,x1_b,loss_2 + loss_1

class Discriminator_256(nn.Module):

    def __init__(self):

        super(Discriminator_256,self).__init__()

        self.l1 = disc_comb(3,64)
        self.l2 = disc_comb(64,128)
        self.l3 = disc_comb(128,256)
        self.l4 = disc_comb(256,256)

        self.l5 = disc_comb(256,512)

        self.loss_comb =  vgg_loss_combine()

    def forward(self,x,vec,words,train_type,cap_len):

        x4 = self.l4(self.l3(self.l2(self.l1(x))))
        
        x = (self.l5(x4))

        x1,f = self.loss_comb(x,vec,words)

        return x1,f,x4

class net_cont(nn.Module):

    def __init__(self):
        super().__init__()

        self.loss_c_text = contrastive_text()

    def forward(self,f,x4,vec,words,cap_len):

        scores_1,scores_2,f_w = self.loss_c_text(f,x4,vec,words,cap_len)

        return scores_1,scores_2
