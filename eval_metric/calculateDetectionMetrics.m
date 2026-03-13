function [metrics] = calculateDetectionMetrics(true_mask, pred_mask)
    % 输入检查
    if ~isequal(size(true_mask), size(pred_mask))
        error('真实掩码和预测掩码尺寸必须相同');
    end
    
    % 确保掩码是二值图像（0或1）
    true_mask = logical(true_mask);
    pred_mask = logical(pred_mask);
    
    % 计算混淆矩阵
    TP = sum(sum(true_mask & pred_mask));   % 真正例
    FP = sum(sum(~true_mask & pred_mask));  % 假正例
    FN = sum(sum(true_mask & ~pred_mask));  % 假反例
    TN = sum(sum(~true_mask & ~pred_mask)); % 真反例

    TP_ = true_mask & pred_mask;   % 真正例
    FP_ = ~true_mask & pred_mask;  % 假正例
    FN_ = true_mask & ~pred_mask;  % 假反例
    TN_ = ~true_mask & ~pred_mask; % 真反例
    T_ = true_mask(:);
    TP_ = TP_(:);
    FP_ = FP_(:);
    FN_ = FN_(:);
    TN_ = TN_(:);
    
    % 1. IoU (交并比)
    union = TP + FP + FN;
    IoU = TP / max(union, eps);  % 避免除零
    
    % 2. nIoU (归一化IoU - 针对小目标调整)
    [L,num] = bwlabel(true_mask,8);
    nIoU = 0;
    for i = 1:num
        id = find(L(:)==i);
        % nIoU = nIoU + TP_(id(i))/max((TP_(id(i)) + FP_(id(i)) + FN_(id(i))), eps);
        nIoU = nIoU + sum(TP_(id))/max((sum(TP_(id)) + sum(FP_(id)) + sum(FN_(id))), eps);
    end
    nIoU = nIoU / max(num, eps);
    
    % 3. Pd (检测概率/召回率)
    Pd = TP / max((TP + FN), eps);
    
    % 4. Fa (虚警率)
    total_negative = FP + TN;
    Fa = FP / max(total_negative, eps);
    
    % 5. Precision (精确率)
    Precision = TP / max((TP + FP), eps);
    
    % 6. F1 Score
    F1 = 2 * (Precision * Pd) / max((Precision + Pd), eps);
    
    % 7. 误检数量
    false_alarms = FP;
    
    % 打包结果
    metrics = struct(...
        'IoU', round(IoU, 8), ...
        'nIoU', round(nIoU, 8), ...
        'Pd', round(Pd, 8), ...
        'Fa_rate', round(Fa, 8), ...
        'Precision', round(Precision, 8), ...
        'F1_score', round(F1, 8), ...
        'False_Alarms', false_alarms, ...
        'TP', TP, ...
        'FP', FP, ...
        'FN', FN ...
    );
    
end