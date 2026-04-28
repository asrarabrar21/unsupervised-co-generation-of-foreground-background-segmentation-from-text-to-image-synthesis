import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import *


device = 'cuda:1'


class skip_attention(nn.Module):

    def __init__(self,low_features,high_features,size):

        super().__init__()

        self.size = size
        self.low_features = low_features
        self.high_features = high_features

        val = int(size / 4)



        self.pool_1 = nn.AvgPool2d((val,val),val)
        self.conv_1 = conv_block('conv',low_features,low_features,(3,3),1,1,True,True,'LeakyReLu')
        self.conv_2 = conv_block('conv',low_features,high_features,(1,1),1,0,True,True,'LeakyReLU')
        self.conv_3 = nn.Conv2d(high_features,high_features,(4,4),1,0)

    def forward(self,high,low):

        low = torch.sigmoid(self.conv_3(self.conv_2(self.conv_1(self.pool_1(low)))))

        high = high * low

        return high


class simple_attention(nn.Module):

    def __init__(self,in_feature,out_feature,size,text_size):

        super(simple_attention,self).__init__()


        self.size = size
        self.in_feature = in_feature
        self.out_feature = out_feature
        self.text_size = text_size

        if(text_size != in_feature):
            self.fc = (nn.Linear(text_size,out_feature))

        # self.layer_0 = linear_block_1(512,in_feature)


        # self.conv_layer = conv_block('conv',out_feature*2,out_feature,(3,3),1,1,True,True,'ReLu')
        self.conv_layer = nn.Conv2d(out_feature*2,out_feature,(1,1),1,0)
        self.relu = nn.LeakyReLU(negative_slope = 0.2,inplace = True)
        
        self.softmax = nn.Softmax(dim = 1)


    def forward(self,image,text):

        image_1 = image

        # text = torch.cat((vec_1,vec_2),2)
        if(self.in_feature != self.text_size):
            text = self.fc(text)

        image =  image.view([-1,self.out_feature,self.size*self.size])

        c = torch.bmm(text,image)

        image = image.view([-1,self.out_feature,self.size,self.size])

        c = self.softmax(c)

        text = text.permute(0,2,1)

        m = torch.bmm(text,c)

        m = m.view([-1,self.out_feature,self.size,self.size])

        x = torch.cat((image,m),1)

        x = self.conv_layer(x)
        x = self.relu(x)

        # x = x + image_1

        return x


class simple_attention_word(nn.Module):

    def __init__(self,in_feature,out_feature,size,text_size,text_length):

        super(simple_attention_word,self).__init__()


        self.size = size
        self.in_feature = in_feature
        self.out_feature = out_feature
        self.text_size = text_size

        # if(text_size != in_feature):
        self.conv = nn.Conv2d(in_feature,out_feature,(3,3),1,1)
        self.fc = (nn.Linear(text_size,out_feature))

        # self.layer_0 = linear_block_1(512,in_feature)

        self.bn = nn.BatchNorm2d(out_feature,affine=False)

        self.conv_layer_shift = nn.Conv2d(out_feature,out_feature,(3,3),1,1)
        self.conv_layer_scale = nn.Conv2d(out_feature,out_feature,(3,3),1,1)

        self.relu = nn.LeakyReLU(negative_slope = 0.2,inplace = True)
        
        self.softmax = nn.Softmax(dim = 1)


    def forward(self,image,text,vec):

        image_1 = image

        image = self.conv(image)

        # text = torch.cat((vec_1,vec_2),2)
        # if(self.in_feature != self.text_size):
        text = self.fc(text)

        image =  image.view([-1,self.out_feature,self.size*self.size])

        c = torch.bmm(text,image)

        image = image.view([-1,self.out_feature,self.size,self.size])

        c = self.softmax(c)

        text = text.permute(0,2,1)

        m = torch.bmm(text,c)

        m = m.view([-1,self.out_feature,self.size,self.size])

        x = self.bn(image)

        scale = self.conv_layer_scale(m)
        shift = self.conv_layer_shift(m)

        x = (x * scale) + shift

        x = (self.relu(x))
        # x = x + image_1

        return x

class calculate_attentions(nn.Module):

    def __init__(self,in_feature,out_feature,size,text_size):

        super().__init__()


        self.size = size
        self.in_feature = in_feature
        self.out_feature = out_feature
        self.text_size = text_size

        # if(text_size != in_feature):
        self.fc = (nn.Linear(text_size,in_feature))

        self.softmax = nn.Softmax(dim = 1)

        self.conv = nn.Conv2d(in_feature+512,out_feature,(1,1),1,0)


    def forward(self,image,text,vec):

        image_1 = image

        # image = self.conv(image)

        vec = vec.expand([-1,512,image.shape[2],image.shape[3]])

        text = self.fc(text)

        image =  image.view([-1,self.in_feature,self.size*self.size])

        c = torch.bmm(text,image)

        image = image.view([-1,self.in_feature,self.size,self.size])

        c = self.softmax(c)

        text = text.permute(0,2,1)

        m = torch.bmm(text,c)

        m = m.view([-1,self.in_feature,self.size,self.size])

        m = torch.cat((m,vec),1)

        m = self.conv(m)

        return m

class DM_Block(nn.Module):

    def __init__(self,in_feature,out_feature,size,text_size,text_length):

        super().__init__()

        self.size = size
        self.in_feature = in_feature
        self.out_feature = out_feature
        self.text_size = text_size
        self.text_length = text_length

        # first need to do the word memory gating

        self.l_gr_1 = nn.Linear(self.in_feature,1)
        self.l_gr_2 = nn.Linear(self.text_size,1)

        self.u_gr_1 = linear_block_2(self.in_feature,self.in_feature)
        self.u_gr_2 = linear_block_2(self.text_size,self.in_feature)

        self.key_l = linear_block_2(self.in_feature,self.in_feature)
        self.value_l = linear_block_2(self.in_feature,self.in_feature)

        # self.conv = conv_block('conv',in_feature,out_feature,(3,3),1,1,True,True,'ReLu')

        # self.conv_1 = conv_block('conv',in_feature,out_feature,(3,3),1,1,False,False,'ReLu')
        # self.conv_2 = conv_block('conv',in_feature,out_feature,(3,3),1,1,False,False,'ReLu')

        self.conv_1 = conv_block_CBN('conv',in_feature,in_feature,(3,3),1,1,True,True,'ReLu',512)

        self.softmax = nn.Softmax(dim = 1)

        self.conv_prob = nn.Conv2d(self.in_feature*2,1,(1,1),1,0)


    def forward(self,image,words,vec,fg):

        image = self.conv_1(image,vec)

        img_mean = image.mean(-1).mean(-1)

        # print(img_mean.shape)

        # This part is word moving towards images
        img_prob = self.l_gr_1(img_mean)
        img_prob = img_prob.reshape([-1,1,1])
        img_prob = img_prob.repeat([1,words.shape[1],1])
        words_prob = self.l_gr_2(words)

        # words_prob = words_prob.view([-1,self.text_length])
        words_prob = torch.sigmoid(words_prob + img_prob)
        # words_prob = words_prob.view([-1,self.text_length,1])

        img_mean = self.u_gr_1(img_mean)
        words = self.u_gr_2(words)

        img_mean = img_mean.view([-1,1,self.in_feature])
        img_mean = img_mean.repeat([1,self.text_length,1])

        # This is updated words based on the visual memory
        words = words_prob * words + (1 - words_prob) * img_mean

        key = self.key_l(words)
        value = self.value_l(words)

        # attention but with gated memory
        # image = self.conv(img)

        image =  image.view([-1,self.in_feature,self.size*self.size])
        c = torch.bmm(key,image)

        image = image.view([-1,self.in_feature,self.size,self.size])
        c = self.softmax(c)

        key = key.permute(0,2,1)

        m = torch.bmm(key,c)

        m = m.view([-1,self.in_feature,self.size,self.size])

        # fg = F.interpolate(fg,[m.shape[2],m.shape[3]],mode = 'bilinear')

        m_cat = torch.cat((m,image),dim = 1)
        m_prob = torch.sigmoid(self.conv_prob(m_cat))

        image = m_prob * image + (1- m_prob) * m

        return image

class simple_attention_word_global(nn.Module):

    def __init__(self,in_feature,out_feature,size,text_size):

        super(simple_attention_word_global,self).__init__()


        self.size = size
        self.in_feature = in_feature
        self.out_feature = out_feature
        self.text_size = text_size

        # if(text_size != in_feature):
        self.conv = nn.Conv2d(in_feature,out_feature,(3,3),1,1)
        self.fc = (nn.Linear(text_size,out_feature))

        # self.layer_0 = linear_block_1(512,in_feature)

        self.bn = nn.BatchNorm2d(out_feature,affine=False)

        # self.conv_layer_shift = conv_block('conv',out_feature,out_feature,(1,1),1,0,False,True,'ReLu')
        # self.conv_layer_scale = conv_block('conv',out_feature,out_feature,(1,1),1,0,False,True,'ReLu')

        self.conv_layer_shift = nn.Conv2d(out_feature+256,out_feature,(1,1),1,0)
        self.conv_layer_scale = nn.Conv2d(out_feature+256,out_feature,(1,1),1,0)

        self.relu = nn.ReLU(inplace = True)
        
        self.softmax = nn.Softmax(dim = 1)


    def forward(self,image,text,vec):

        image_1 = image

        image = self.conv(image)

        vec = vec.expand([-1,256,image.shape[2],image.shape[3]])

        # text = torch.cat((vec_1,vec_2),2)
        # if(self.in_feature != self.text_size):
        text = self.fc(text)

        image =  image.view([-1,self.out_feature,self.size*self.size])

        c = torch.bmm(text,image)

        image = image.view([-1,self.out_feature,self.size,self.size])

        c = self.softmax(c)

        text = text.permute(0,2,1)

        m = torch.bmm(text,c)

        m = m.view([-1,self.out_feature,self.size,self.size])

        x = self.bn(image)

        m = torch.cat((m,vec),1)

        scale = self.conv_layer_scale(m)
        shift = self.conv_layer_shift(m)

        x = (x * scale) + shift

        x = (self.relu(x))
        # x = x + image_1

        return x

class channel_attention(nn.Module):

    def __init__(self,in_channels):

        super().__init__()

        self.fc_q = nn.Linear(in_channels*2,in_channels*2)
        self.fc_k = nn.Linear(256+128,in_channels*2)
        self.fc_v = nn.Linear(256+128,in_channels)

        self.in_channels = in_channels
        self.softmax = nn.Softmax(dim = 1)
        self.sig = nn.Sigmoid()

    def forward(self,x,vec):

        vec = vec.view([-1,256+128])
        x_avg = x.mean(-1).mean(-1)

        x_max,_ = torch.max(x,dim = -1)
        x_max,_ = torch.max(x_max,dim = -1)

        q = torch.cat((x_max,x_avg),1)
        q = self.fc_q(q)
        k = self.fc_k(vec)
        v = self.fc_v(vec)

        q = q.view([-1,1,self.in_channels*2])
        k = k.view([-1,self.in_channels*2,1])
        v = v.view([-1,1,self.in_channels])

        m = torch.bmm(q,k)
        n = torch.bmm(m,v)

        n = n.view([-1,self.in_channels,1,1])
        # n = self.softmax(n)
        n = self.sig(n)

        x = x * n 

        return x


class spatial_attention(nn.Module):

    def __init__(self,val):

        super().__init__()

        size = val ** 2

        self.fc_q = nn.Linear(size*2,size*2)
        self.fc_k = nn.Linear(256+128,size*2)
        self.fc_v = nn.Linear(256+128,size)

        self.size = size
        self.val = val
        self.softmax = nn.Softmax(dim = 2)
        self.sig = nn.Sigmoid()

    def forward(self,x,vec):

        x_avg = x.mean(1)
        x_max,_ = torch.max(x,1)

        vec = vec.view([-1,256+128])

        x_avg = x_avg.view([-1,1,self.size])
        x_max= x_max.view([-1,1,self.size])

        q = torch.cat((x_avg,x_max),2)

        q = self.fc_q(q)
        k = self.fc_k(vec)
        v = self.fc_v(vec)

        k = k.view([-1,self.size*2,1])
        v = v.view([-1,1,self.size])

        m = torch.bmm(q,k)
        n = torch.bmm(m,v)

        # n = self.softmax(n)
        n = self.sig(n)
        n = n.view([-1,1,self.val,self.val])

        x = x * n 

        return x


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class Positionwise_FeedForward_Layer(nn.Module):

    def __init__(self,dim_in,dim_out):

        super(Positionwise_FeedForward_Layer,self).__init__()

        self.dim_in = dim_in
        self.dim_out = dim_out

        self.norm = nn.LayerNorm(dim_in,eps = 1e-6)
        self.fc1 = (nn.Linear(dim_in,dim_out))
        self.lrelu1 = nn.LeakyReLU(negative_slope = 0.2)
        self.fc2 = (nn.Linear(dim_out,dim_out))
        self.lrelu2 = nn.LeakyReLU(negative_slope = 0.2)

    def forward(self,x):

        x_1 = x
        
        x = self.norm(x)

        x = self.lrelu1(self.fc1(x))
        x = self.lrelu2(self.fc2(x))

        x = x_1 + x
        return x


class Attention_block(nn.Module):

    def __init__(self,d_in,d_k,d_v):

        super(Attention_block,self).__init__()

        # This is on the textual representation
        self.d_in = d_in
        self.d_k = d_k
        self.d_v = d_v

        self.fc_q = (nn.Linear(self.d_in,self.d_k))
        self.fc_k = (nn.Linear(self.d_in,self.d_k))
        self.fc_v = (nn.Linear(self.d_in,self.d_v))

        self.softmax = nn.Softmax(dim = -1)


    def forward(self,x):

        x1 = x

        # This is query
        x_q = self.fc_q(x)
        # This is key
        x_k = self.fc_k(x)
        # This is value
        x_v = self.fc_v(x)

        # softmax product inside

        x_k = torch.transpose(x_k,1,2)

        x_q = x_q/(self.d_k **0.5)

        inner = self.softmax(torch.bmm(x_q,x_k))

        outer = torch.bmm(inner,x_v)

        x = x1 + x

        return outer


class Attention_block_trans(nn.Module):

    def __init__(self,d_in,d_k,d_v):

        super(Attention_block_trans,self).__init__()

        # This is on the textual representation
        self.d_in = d_in
        self.d_k = d_k
        self.d_v = d_v

        self.fc_q = (nn.Linear(self.d_in,self.d_k))
        self.fc_k = (nn.Linear(self.d_in,self.d_k))
        self.fc_v = (nn.Linear(self.d_in,self.d_v))

        self.softmax = nn.Softmax(dim = -1)

        self.l1 = nn.Linear(d_in,d_in)
        self.relu = nn.ReLU(inplace = True)


    def forward(self,x):

        # x = x.permute(0,2,1)

        x1 = x

        # This is query
        x_q = self.fc_q(x)
        # This is key
        x_k = self.fc_k(x)
        # This is value
        x_v = self.fc_v(x)

        # softmax product inside

        x_k = torch.transpose(x_k,1,2)

        x_q = x_q/(self.d_k **0.5)

        inner = self.softmax(torch.bmm(x_q,x_k))

        outer = torch.bmm(inner,x_v)

        x = self.relu(self.l1(outer))

        x = x1 + x

        # x = x.permute(0,2,1)

        return x


class Attention_block_trans_count(nn.Module):

    def __init__(self,d_in,d_k,d_v,count):

        super().__init__()
        
        layers = []
        for i in range(count):
            layers.append(Attention_block_trans(d_in,d_k,d_v))

        self.layer = nn.Sequential(*layers)

    def forward(self,x):

        x1 = x

        x = self.layer(x)

        x1 = x + x

        return x

class connection_block_e_d(nn.Module):

    # This block goes from the encoder to the decoder
    def __init__(self,in_channels,out_channels):

        super(connection_block_e_d,self).__init__()

        self.layer_1  = (nn.Conv2d(in_channels,out_channels,(1,1),1,0))
        self.softmax = nn.Softmax(dim = -1)
        self.layer_2 = (nn.Conv2d(out_channels*2,out_channels,(1,1),1,0))
        # self.layer_2 = conv_block('conv',out_channels*2,out_channels,(3,3),1,1,True,True,'LeakyReLU')
        
    def forward(self,text,img):
        # reshaping it to the matrix
        img = self.layer_1(img)
        shape_0,shape_1,shape_2 = img.shape[1],img.shape[2],img.shape[3]
        img = img.view([-1,img.shape[1],img.shape[2]*img.shape[3]])
        img = torch.transpose(img,1,2)
        # transposing for matrix multiplication
        text = torch.transpose(text,1,2)

        val = self.softmax(torch.bmm(img,text))

        img = torch.transpose(img,1,2)
        img = img.view([-1,shape_0,shape_1,shape_2])

        text = torch.transpose(text,1,2)

        text = torch.bmm(val,text)
        text = torch.transpose(text,1,2)
        text = text.reshape([-1,shape_0,shape_1,shape_2])
        text = torch.cat((text,img),1)
        text = self.layer_2(text)

        return text

class connection_block_d_e(nn.Module):

    def __init__(self,in_channels,out_channels):

        super(connection_block_d_e,self).__init__()

        self.layer_1  = (nn.Conv2d(in_channels,out_channels,(1,1),1,0))
        self.softmax = nn.Softmax(dim = -1)

    def forward(self,img,text):
        
        # reshaping it to the matrix
        img = self.layer_1(img)
        img = img.view([-1,img.shape[1],img.shape[2]*img.shape[3]])
        # transposing for matrix multiplication
        # img = img.transpose(img,1,2)

        val = self.softmax(torch.bmm(text,img))

        img = torch.transpose(img,1,2)

        img = torch.bmm(val,img)
        img = torch.cat((img,text),2)
        
        return img

class transformer_block(nn.Module):

    def __init__(self,a,b,c,n):

        super().__init__()

        enc = nn.TransformerEncoderLayer(a,b,dim_feedforward = c)
        self.enc_block = nn.TransformerEncoder(enc,num_layers=n)

    def forward(self,text):
        text = text.permute(1,0,2)

        text = self.enc_block(text)

        text = text.permute(1,0,2)

        return text

class connection_and_attention(nn.Module):

    def __init__(self,d_in,d_k,d_v,d_final,in_channels,out_channels):

        super(connection_and_attention,self).__init__()

        self.layer_0 = nn.Linear(d_in+256,256)
        self.layer_1 = connection_block_d_e(in_channels,d_in)
        self.layer_2 = Attention_block(d_in+d_in,d_k,d_v)
        self.layer_3 = Positionwise_FeedForward_Layer(d_v,d_final)
        self.layer_4 = connection_block_e_d(in_channels,d_final)
        self.layer_5 = Positionwise_FeedForward_Layer(d_final,d_in)
        self.layer_6 = nn.Linear(d_final,d_in+256)
        self.layer_7 = nn.Conv2d(d_final,in_channels,(1,1),1,0)

    def forward(self,image,text):

        # print(text.shape)
        # print(vec.shape)

        text_1 = text
        image_1 = image

        # text = torch.cat((vec,text),2)    

        # print(text.shape)

        text = self.layer_0(text)
        text = self.layer_1(image,text)
        text = self.layer_2(text)
        text = self.layer_3(text)
        image = self.layer_4(text,image)
        text = self.layer_5(text)
        text = self.layer_6(text)
        image = self.layer_7(image)
        
        image = image + image_1
        text_1 = text + text_1

        return image,text

class connection_and_attention_transformer(nn.Module):

    def __init__(self,d_in,d_k,d_v,d_final,in_channels,out_channels,depth = 1):

        super().__init__()

        self.layer_0 = nn.Linear(d_in+256,256)
        self.layer_1 = connection_block_d_e(in_channels,d_in)
        self.layer_2 = transformer_block(d_in+d_in,4,d_final,depth)
        self.layer_3 = connection_block_e_d(in_channels,d_final)

        self.layer_4 = nn.Conv2d(d_final,in_channels,(1,1),1,0)
        
    def forward(self,image,text):

        text_1 = text
        image_1 = image

        text = self.layer_0(text)
        text = self.layer_1(image,text)
        text = self.layer_2(text)
        image = self.layer_3(text,image)
        image = self.layer_4(image)

        image = image + image_1
        text_1 = text + text_1
        
        return image,text
