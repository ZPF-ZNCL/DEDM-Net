clear;clc;

% img_path = ['D:\code\DiffusionModel\ResidualFFT_Diffusion_Detection\results\test_timestep_5'];
img_path = ['D:\code\DiffusionModel\DEDM-Net\results\test_timestep_5'];
% img_path = ['D:\Datasets\sirst-master\256\diff_img\test'];
% Tar_img_path = ['D:\Datasets\NUDT-SIRST\sim_images_new'];
% pos_path = ['D:\Datasets\NUDT-SIRST\sim_masks_new'];

% Tar_img_path = ['D:\Datasets\NUDT-SIRST\new\images\test'];
% pos_path = ['D:\Datasets\NUDT-SIRST\new\masks\test'];

Tar_img_path = ['D:\Datasets\sirst-master\256\images\test'];
pos_path = ['D:\Datasets\sirst-master\256\masks\test'];

img_dir = dir([img_path,'/*.png']);

F_list = [];
for num = 4:length(img_dir)
    mask = importdata([pos_path,'/',img_dir(num).name]);
    img = importdata([Tar_img_path,'/',img_dir(num).name]);
    bg_img = importdata([img_path,'/',img_dir(num).name]);
     if ndims(img)>2
        img = rgb2gray(img);
     end
    % img = double(rgb2gray(img));
    img = double(img);
    bg_img = double(rgb2gray(bg_img));
    % bg_img = double(bg_img);
    mask = imbinarize(mask);

    CC_img = double(img-bg_img);
    % imshow(CC_img,[-20,50])
    % pause(0.5)
    % CC_img(CC_img<=10) = 0;

    Whole_BSF = std2(img.* (1-mask))/std2(CC_img.* (1-mask));
    tar_img = CC_img .* mask;
    tar_eng = tar_img(tar_img>0);
    if isempty(find(mask>0, 1))
        continue
    end
    if isempty(tar_eng)
        eng = 0;
    else
        eng = mean(tar_eng);
    end
    CC_snr = eng/std2(CC_img);

    notar_img = CC_img .* (1-mask);
    MSE = notar_img(:).^2;
    MSE = mean(MSE);
    PSNR = 10*log10(max(bg_img(:))^2/MSE);
    SSIM = ssim(img.* (1-mask),bg_img.* (1-mask));

    F_list = [F_list;eng,std2(CC_img),CC_snr,Whole_BSF,PSNR,SSIM];
end
result = mean(F_list);
result = [result;F_list];