"""Training script for the COSAM text-to-image model."""

import os

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

from cosam.blocks import add_sn, weights_init
from cosam.dataset import cub_bird_inception_w_e, word_to_caption
from cosam.discriminator import Discriminator_256, net_cont
from cosam.generator import CA_NET, Generator
from cosam.losses import model_loss, model_loss_disc, return_seg, save_img, save_map
from cosam.text_encoder import KL_loss, RNN_encoder

batch_size = 32
num_epochs = 600
RUN_NAME = 'cosam'
RESULTS_DIR = f'./results/{RUN_NAME}'
TRAIN_RESULTS_DIR = f'{RESULTS_DIR}/train'
CHECKPOINT_DIR = f'./models_saving/{RUN_NAME}'
TEXT_ENCODER_CHECKPOINT = './models_saving/old_model_word_latent_style_cosam_ca_word_1/state.pt'
RESUME_CHECKPOINT = f'{CHECKPOINT_DIR}/48_1/state.pt'
TRAIN_SPLIT = './train_names_150.txt'
TEST_SPLIT = './test_names_50.txt'
DEVICE_IDS = [0, 1]
DEVICE = 'cuda:0'

transform_img = transforms.Compose(
    [
        transforms.Resize((int(256 * 76 / 64), int(256 * 76 / 64)), 2),
        transforms.RandomCrop(256),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)


def build_dataloaders():
    train_dataset = cub_bird_inception_w_e(TRAIN_SPLIT, transform=transform_img)
    test_dataset = cub_bird_inception_w_e(TEST_SPLIT, transform=transform_img)
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=32)
    test_loader = DataLoader(test_dataset, shuffle=True, batch_size=batch_size, num_workers=32)
    return [train_loader, test_loader]


def prepare_output_dirs():
    for directory in [
        f'{TRAIN_RESULTS_DIR}/imgs',
        f'{TRAIN_RESULTS_DIR}/imgs_64',
        f'{TRAIN_RESULTS_DIR}/imgs_128',
        f'{TRAIN_RESULTS_DIR}/imgs_256',
        f'{TRAIN_RESULTS_DIR}/attn_64',
        f'{TRAIN_RESULTS_DIR}/attn_128',
        f'{TRAIN_RESULTS_DIR}/attn_256',
        f'{TRAIN_RESULTS_DIR}/attn_a',
        f'{TRAIN_RESULTS_DIR}/attn_b',
        f'{TRAIN_RESULTS_DIR}/attn_c',
        CHECKPOINT_DIR,
    ]:
        os.makedirs(directory, exist_ok=True)


dataloaders = build_dataloaders()

rnn_encoder_g = RNN_encoder().to(DEVICE)
rnn_encoder_d = RNN_encoder().to(DEVICE)
ca_net = CA_NET().to(DEVICE)
netG = Generator().to(DEVICE)
netD_2 = Discriminator_256().to(DEVICE)
netC = net_cont().to(DEVICE)

netG.apply(weights_init)
netC.apply(weights_init)
ca_net.apply(weights_init)
netD_2.apply(weights_init)

netG.apply(add_sn)
# netC.apply(add_sn)
ca_net.apply(add_sn)
netD_2.apply(add_sn)

lr_d = 0.0002
lr_g = 0.0002

optimizer_ca = optim.Adam(ca_net.parameters(), lr=lr_g,betas = (0.5,0.999))
optimizerG = optim.Adam(netG.parameters(), lr=lr_g,betas = (0.5,0.999))
optimizerD_2 = optim.Adam(netD_2.parameters(), lr=lr_d,betas = (0.5,0.999))
optimizerC = optim.Adam(netC.parameters(), lr=lr_g,betas = (0.5,0.999))

ema_ca = ExponentialMovingAverage(ca_net.parameters(),decay = 0.999)
ema_G = ExponentialMovingAverage(netG.parameters(),decay = 0.999)
ema_D = ExponentialMovingAverage(netD_2.parameters(),decay = 0.999)
ema_C = ExponentialMovingAverage(netC.parameters(),decay = 0.999)

state = torch.load(TEXT_ENCODER_CHECKPOINT, map_location='cpu')

rnn_encoder_d.load_state_dict(state['rnn_encoder_d'])
rnn_encoder_g.load_state_dict(state['rnn_encoder_g'])

del state

rnn_encoder_g = nn.DataParallel(rnn_encoder_g, device_ids=DEVICE_IDS)
rnn_encoder_d = nn.DataParallel(rnn_encoder_d, device_ids=DEVICE_IDS)
ca_net = nn.DataParallel(ca_net, device_ids=DEVICE_IDS)
netG = nn.DataParallel(netG, device_ids=DEVICE_IDS)
netD_2 = nn.DataParallel(netD_2, device_ids=DEVICE_IDS)

state = torch.load(RESUME_CHECKPOINT, map_location='cpu')

ca_net.load_state_dict(state['ca_net'])
optimizer_ca.load_state_dict(state['ca_net_opt'])
netG.load_state_dict(state['net_G'])
optimizerG.load_state_dict(state['net_G_opt'])
netD_2.load_state_dict(state['net_D_2'])
optimizerD_2.load_state_dict(state['net_D_opt_2'])
netC.load_state_dict(state['net_C'])
optimizerC.load_state_dict(state['net_C_opt'])
ema_ca.load_state_dict(state['ca_ema'])
ema_G.load_state_dict(state['G_ema'])
ema_D.load_state_dict(state['D_ema'])
ema_C.load_state_dict(state['C_ema'])

del state

print('From here on training')
prepare_output_dirs()

f_1 = open(f'{TRAIN_RESULTS_DIR}/caption.txt', 'w')

for epoch in tqdm(range(num_epochs)):

    print('===============================================================')
    print('epoch:','----->',epoch,'---- lr :','----->',lr_d)
    print('This is attention_modal_cat_uncond with ADAM')
    
    count = 0
    
    for dataloader in dataloaders:

        with torch.no_grad():
            disc_loss = 0
            gen_loss = 0

        iterator = iter(dataloader)
        print('dataloader:',count)

        rnn_encoder_g.train()
        rnn_encoder_d.train()
        ca_net.train()
        netG.train()
        
        for i, data in (enumerate(tqdm(dataloader, 0))):

            # if(i > 804):
            #     continue
            
            images,name = data
            cap_num_1,cap_len_1,cap,cap_toke = word_to_caption(name, 0)

            images = images.to(DEVICE)
            cap_num_1 = torch.tensor(cap_num_1, device=DEVICE)

            noise = torch.randn([images.shape[0],256],device = DEVICE)
            noise_1 = torch.randn([images.shape[0],256],device = DEVICE)

            images_128 = F.interpolate(images, size=[128, 128])
            
            if(images.shape[0] == 1):
                continue

            # from now onwards we train the D first
            for p in netD_2.parameters():
                p.requires_grad = True

            for p in rnn_encoder_d.parameters():
                p.requires_grad = True

            optimizerD_2.zero_grad()
            optimizerG.zero_grad()
            optimizerC.zero_grad()
            rnn_encoder_g.zero_grad()
            rnn_encoder_d.zero_grad()
            optimizer_ca.zero_grad()

            text_g,hidden_g = rnn_encoder_g(cap_num_1)
            text_d,hidden_d = rnn_encoder_d(cap_num_1)

            text_1 = torch.cat((text_d,text_g),dim = 2)
            hidden_1 = torch.cat((hidden_d,hidden_g),dim = 1)

            vec_1,vec_2,word_1,mu_1,var_1 = ca_net(hidden_1.detach(),text_1.detach())
            fake_1,fake_2,fake_1_c,fake_2_c,_,_,_ = netG(vec_1,vec_2,word_1,noise,noise_1)

            fake_1 = fake_1.to(DEVICE)

            hidden_1 = hidden_1.to(DEVICE)
            text_1 = text_1.to(DEVICE)
            
            value_2 = model_loss_disc(netD_2,netC,images_128,fake_1.detach(),fake_2
                                    ,hidden_1.detach(),text_1.detach(),'d_true',cap_len_1)

            value = value_2

            with torch.no_grad():
                disc_loss += value

            value.backward()

            optimizerD_2.step()
            optimizerC.step()

            ema_D.update()
            ema_C.update()

            rnn_encoder_g.zero_grad()
            rnn_encoder_d.zero_grad()
            optimizer_ca.zero_grad()
            optimizerD_2.zero_grad()
            optimizerG.zero_grad()

            for p in netD_2.parameters():
                p.requires_grad = False

            value_1 = model_loss(netD_2,netC,fake_1,hidden_1.detach(),text_1.detach(),'g_train',cap_len_1)

            mu_1 = mu_1.to(DEVICE)
            var_1 = var_1.to(DEVICE)

            value = value_1 + KL_loss(mu_1, var_1)

            value.backward()

            with torch.no_grad():
                gen_loss += value 

            optimizerG.step()
            optimizer_ca.step()

            ema_G.update()
            ema_ca.update()

            # break
        
        count += 1

        with torch.no_grad():

            images,name = next(iterator)
            cap_num_1,cap_len_1,cap,cap_toke = word_to_caption(name, 0)

            images = images.to(DEVICE)
            cap_num_1 = torch.tensor(cap_num_1, device=DEVICE)

            rnn_encoder_d.eval()
            rnn_encoder_g.eval()
            ca_net.eval()  
            netG.eval()

            text_g,hidden_g = rnn_encoder_g(cap_num_1)
            text_d,hidden_d = rnn_encoder_d(cap_num_1)

            text_1 = torch.cat((text_d,text_g),dim = 2)
            hidden_1 = torch.cat((hidden_d,hidden_g),dim = 1)

            noise = torch.randn([images.shape[0],256],device = DEVICE)
            noise_1 = torch.randn([images.shape[0],256],device = DEVICE)

            vec_1,vec_2,word_1,mu_1,var_1 = ca_net(hidden_1.detach(),text_1.detach())
            fake_1,fake_2,fake_1_c,fake_2_c,_,_,_ = netG(vec_1,vec_2,word_1,noise,noise_1,train = False)

            with ema_ca.average_parameters():
                vec_1,vec_2,word_1,mu_1,var_1 = ca_net(hidden_1.detach(),text_1.detach())
            
            with ema_G.average_parameters():
                fake_3,fake_2,fake_3_c,fake_2_c,a_16,b_32,c_64 = netG(vec_1,vec_2,word_1,noise,noise_1,train = False)
            
            print('disc_loss----->',disc_loss)
            print('gen_loss------>',gen_loss)
            
            in_count = 0
            f_1.write(str(epoch)+'_'+str(count)+'\n')
            for ele in cap[:36]:
                f_1.write(str(in_count) + '.')
                f_1.write(ele+'\n')
                in_count += 1

            f_1.flush()

            root_path = f'{TRAIN_RESULTS_DIR}/'
            path_main_segs_64 = root_path + 'imgs_64/' + str(epoch) + '_' + str(count)
            path_main_segs_128 = root_path + 'imgs_128/' + str(epoch) + '_' + str(count)
            path_main_attn_64 = root_path + 'attn_64/' + str(epoch) + '_' + str(count)
            path_main_attn_128 = root_path + 'attn_128/' + str(epoch) + '_' + str(count)
            path_main_attn_256 = root_path + 'attn_256/' + str(epoch) + '_' + str(count)
            path_main_attn_a = root_path + 'attn_a/' + str(epoch) + '_' + str(count)
            path_main_attn_b = root_path + 'attn_b/' + str(epoch) + '_' + str(count)
            path_main_attn_c = root_path + 'attn_c/' + str(epoch) + '_' + str(count)
            path_main_segs_256 = root_path + 'imgs_256/' + str(epoch) + '_' + str(count)
            path_imgs = root_path + 'imgs/' + str(epoch) + '_' + str(count)
            

            images = F.interpolate(images,(128,128))
            images = images / 2 + 0.5
            fake_1 = fake_1 / 2 + 0.5
            fake_2 = fake_2 / 2 + 0.5
            fake_3 = fake_3 / 2 + 0.5

            fake_1_c = return_seg(fake_1_c)
            fake_2_c = return_seg(fake_2_c)
            fake_3_c = return_seg(fake_3_c)

            fake_1_16 = return_seg(a_16)
            fake_2_32 = return_seg(b_32)
            fake_3_64 = return_seg(c_64)

            fake_3_64_1 = (fake_3_64>0.5).float()
            fake_3_64 = fake_3_64 * fake_3_64_1

            save_img(images,path_imgs)
            save_img(fake_1,path_main_segs_64)
            save_img(fake_2,path_main_segs_128)
            save_img(fake_3,path_main_segs_256)

            save_map(fake_3_c,path_main_attn_256)
            save_map(fake_2_c,path_main_attn_128)
            save_map(fake_1_c,path_main_attn_64)

            save_map(fake_3_64,path_main_attn_c)
            save_map(fake_2_32,path_main_attn_b)
            save_map(fake_1_16,path_main_attn_a)

            state = {
            'net_G' : netG.state_dict(),
            'net_G_opt' : optimizerG.state_dict(),
            'ca_net' : ca_net.state_dict(),
            'ca_net_opt' : optimizer_ca.state_dict(),
            'net_D_2' : netD_2.state_dict(),
            'net_D_opt_2' : optimizerD_2.state_dict(),
            'net_C' : netC.state_dict(),
            'net_C_opt' : optimizerC.state_dict(),
            'ca_ema' : ema_ca.state_dict(),
            'G_ema' : ema_G.state_dict(),
            'D_ema' : ema_D.state_dict(),
            'C_ema' : ema_C.state_dict(),
            }

            torch.save(state, os.path.join(CHECKPOINT_DIR, 'state.pt'))
