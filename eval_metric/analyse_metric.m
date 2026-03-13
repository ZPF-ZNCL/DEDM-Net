clear;clc;

% img_path = ['D:\code\DiffusionModel\ResidualFFT_Diffusion_Detection\results\mask_timestep_5'];
img_path = ['D:\code\DiffusionModel\ResidualFFT_Diffusion_Fin\history\results_new_b11\mask_timestep_5'];
% img_path = ['D:\code\DiffusionModel\ResidualFFT_Diffusion\results_v9_盲处理扣去mask\mask_timestep_5'];
% pos_path = ['D:\Datasets\NUDT-SIRST\sim_masks_new'];
pos_path = ['D:\Datasets\NUDT-SIRST\new\masks\test'];

img_dir = dir([img_path,'/*.png']);

F_list = [];
for num = 1:length(img_dir)

    true_mask = importdata([pos_path,'/',img_dir(num).name]);
    pred_mask = importdata([img_path,'/',img_dir(num).name]);

    true_mask = double(true_mask);
    pred_mask = double(rgb2gray(pred_mask));
    pred_mask(pred_mask<100) = 0;
    pred_mask(pred_mask>=100) = 255;

    [metrics] = calculateDetectionMetrics(true_mask, pred_mask);

    F_list = [F_list;metrics.IoU,metrics.nIoU,metrics.Pd,metrics.Fa_rate,metrics.Precision,metrics.F1_score,metrics.False_Alarms];
end

result = mean(F_list);
result = [result;F_list];

% 打印结果
disp('===== 小目标检测指标 =====');
disp(['IoU:        ', num2str(result(1,1))]);
disp(['nIoU:       ', num2str(result(1,2))]);
disp(['Pd (Recall): ', num2str(result(1,3))]);
disp(['Fa Rate:    ', num2str(result(1,4))]);
disp(['Precision:  ', num2str(result(1,5))]);
disp(['F1 Score:   ', num2str(result(1,6))]);
disp(['False Alarms: ', num2str(result(1,7))]);
disp('=========================');