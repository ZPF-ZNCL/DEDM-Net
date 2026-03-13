clear;clc;

% img_path = ['D:\code\DiffusionModel\ResidualFFT_Diffusion_Detection\results\mask_timestep_5'];
img_path = ['D:\code\DiffusionModel\ResidualFFT_Diffusion_Fin\results\mask_timestep_5'];
% pos_path = ['D:\Datasets\NUDT-SIRST\sim_masks_new'];
pos_path = ['D:\Datasets\NUDT-SIRST\new\masks\test'];

img_dir = dir([img_path,'/*.png']);

F_list = [];
for num = 1:length(img_dir)

    img = importdata([pos_path,'/',img_dir(num).name]);
    bg_img = importdata([img_path,'/',img_dir(num).name]);

    img = double(img);
    bg_img = double(rgb2gray(bg_img));
    bg_img = double(bg_img);
    CC_img = double(img-bg_img);

    MSE = CC_img(:).^2;
    MSE = mean(MSE);
    PSNR = 10*log10(max(bg_img(:))^2/MSE);
    SSIM = ssim(img,bg_img);

    if PSNR == Inf || PSNR == -Inf || isnan(PSNR)
        continue
    end

    F_list = [F_list;PSNR,SSIM];
end
result = mean(F_list);
result = [result;F_list];