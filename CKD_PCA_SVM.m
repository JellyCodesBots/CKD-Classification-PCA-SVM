%% Chronic Kidney Disease Classification Using Principal Component Analysis and Non-Linear Kernel SVMs

clc; clear all; clf;
rng(42);

opts = detectImportOptions('kidney_disease.csv', 'TextType', 'string');
opts = setvartype(opts, 'string');
T = readtable('kidney_disease.csv', opts);

T.id = [];

for col = 1:width(T)
    T.(col) = strtrim(erase(T.(col), ["\t", char(9), """"]));
end

numCols = ["age","bp","sg","al","su","bgr","bu","sc","sod","pot","hemo","pcv","wc","rc"];
for c = numCols
    T.(c) = str2double(T.(c));
    T.(c)(isnan(T.(c))) = median(T.(c), 'omitnan');
end

catMaps = {
    "rbc","normal","abnormal";   "pc","normal","abnormal";
    "pcc","notpresent","present"; "ba","notpresent","present";
    "htn","no","yes";             "dm","no","yes";
    "cad","no","yes";             "appet","good","poor";
    "pe","no","yes";              "ane","no","yes"
};

for i = 1:size(catMaps, 1)
    colName = catMaps{i,1};
    numCol = nan(height(T), 1);
    numCol(T.(colName) == catMaps{i,2}) = 0;
    numCol(T.(colName) == catMaps{i,3}) = 1;
    numCol(isnan(numCol)) = mode(numCol(~isnan(numCol)));
    T.(colName) = numCol;
end

y = double(T.classification == "ckd");
T.classification = y;
writetable(T, 'ckd_cleaned.csv');

X = table2array(T(:, 1:end-1));

cv = cvpartition(y, 'HoldOut', 0.20);
X_train_raw = X(training(cv), :);
y_train     = y(training(cv));
X_test_raw  = X(test(cv), :);
y_test      = y(test(cv));

[X_train, mu, sigma] = zscore(X_train_raw);
X_test = (X_test_raw - mu) ./ sigma;

[coeff, score_train, latent, ~, explained] = pca(X_train);
score_test = X_test * coeff;
cumVar = cumsum(explained);

k90 = find(cumVar >= 90, 1, 'first');
fprintf('Components needed for >=90%% variance: %d (%.2f%%)\n\n', k90, cumVar(k90));

figure('Color', 'w', 'Position', [100 100 850 400]);
subplot(1,2,1);
bar(1:15, explained(1:15), 'FaceColor', [0.15 0.45 0.75]);
xlabel('Principal Component'); ylabel('Individual Variance (%)');
title('PCA Scree Plot (Top 15 Components)'); grid on;

subplot(1,2,2);
plot(1:24, cumVar, '-o', 'LineWidth', 2, 'Color', [0.85 0.33 0.10]); hold on;
yline(90, '--k', '90% Variance Threshold', 'LineWidth', 1.2);
xlabel('Number of Principal Components (k)'); ylabel('Cumulative Variance (%)');
title('Cumulative Explained Variance'); ylim([0 105]); grid on;

R = corr(X_train_raw, 'Rows', 'pairwise');
featureNames = T.Properties.VariableNames(1:end-1);
figure('Color', 'w', 'Position', [100 100 950 750]);
h = heatmap(featureNames, featureNames, R);
h.Title = 'Correlation Heatmap of CKD Clinical Features';
h.XLabel = 'Clinical Features';
h.YLabel = 'Clinical Features';
h.Colormap = turbo;
h.ColorLimits = [-1 1];

rng(42);
cv5 = cvpartition(y, 'KFold', 5);

templates = {
    'K-Nearest Neighbors',  fitcknn(X, y, 'NumNeighbors', 5, 'Standardize', true, 'CVPartition', cv5);
    'Linear Kernel SVM',    fitcsvm(X, y, 'KernelFunction', 'linear', 'BoxConstraint', 1, 'Standardize', true, 'CVPartition', cv5);
    'Polynomial SVM (d=2)', fitcsvm(X, y, 'KernelFunction', 'polynomial', 'PolynomialOrder', 2, 'BoxConstraint', 1, 'Standardize', true, 'CVPartition', cv5);
    'RBF Kernel SVM',       fitcsvm(X, y, 'KernelFunction', 'rbf', 'KernelScale', 'auto', 'BoxConstraint', 1, 'Standardize', true, 'CVPartition', cv5)
};

numModels   = size(templates, 1);
ModelName   = strings(numModels, 1);
Accuracy    = zeros(numModels, 1);
Sensitivity = zeros(numModels, 1);
Specificity = zeros(numModels, 1);
MCC         = zeros(numModels, 1);
AUC         = zeros(numModels, 1);

figure('Color', 'w', 'Position', [150 150 650 500]); hold on;
colors = {'#7E2F8E', '#0072BD', '#D95319', '#77AC30'};

for m = 1:numModels
    ModelName(m) = templates{m, 1};
    cvMdl = templates{m, 2};
    [y_pred, scores] = kfoldPredict(cvMdl);
    
    TP = sum((y_pred == 1) & (y == 1));
    TN = sum((y_pred == 0) & (y == 0));
    FP = sum((y_pred == 1) & (y == 0));
    FN = sum((y_pred == 0) & (y == 1));
    
    Accuracy(m)    = (TP + TN) / length(y);
    Sensitivity(m) = TP / (TP + FN);
    Specificity(m) = TN / (TN + FP);
    MCC(m)         = (TP*TN - FP*FN) / sqrt((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN));
    
    [fpr, tpr, ~, AUC(m)] = perfcurve(y, scores(:,2), 1);
    plot(fpr, tpr, 'LineWidth', 2.2, 'Color', colors{m}, ...
        'DisplayName', sprintf('%s (AUC = %.4f)', ModelName(m), AUC(m)));
end

xlim([-0.005 0.35]);
ylim([0.90 1.005]);
xlabel('False Positive Rate (1 - Specificity)');
ylabel('True Positive Rate (Sensitivity)');
title('Zoomed ROC Curve Comparison (Top-Left Region, N = 400)');
legend('Location', 'SouthEast'); grid on;

ResultsTable = table(ModelName, Accuracy, Sensitivity, Specificity, MCC, AUC);
disp('=== 5-FOLD CROSS-VALIDATED CLASSIFICATION COMPARISON (N = 400) ===');
disp(ResultsTable);


figure('Color', 'w', 'Position', [150 150 1000 450]);
performanceMetrics = [Accuracy*100, ...
                      Sensitivity*100, ...
                      Specificity*100];

subplot(1,2,1);
bar(performanceMetrics, 'grouped');
set(gca, 'XTick', 1:numModels, ...
    'XTickLabel', cellstr(ModelName));
xtickangle(20);
ylabel('Performance (%)');
xlabel('Classification Algorithms');
title('Classification Performance Comparison');
legend('Accuracy', 'Sensitivity', 'Specificity', ...
       'Location', 'best');
ylim([0 105]);
grid on;
box on;

subplot(1,2,2);
bar(MCC, 'FaceColor', [0.47 0.67 0.19]);
set(gca, 'XTick', 1:numModels, ...
    'XTickLabel', cellstr(ModelName));
xtickangle(20);
ylabel('Matthews Correlation Coefficient');
xlabel('Classification Algorithms');
title('MCC Comparison');
ylim([-1 1]);
yline(0, '--k');
grid on;
box on;

k_list = [2, 4, 6, 8, 10, 12, 15, 20, 24];
acc_linear_pca = zeros(size(k_list));
acc_rbf_pca    = zeros(size(k_list));

for idx = 1:length(k_list)
    k = k_list(idx);
    mdl_lin = fitcsvm(score_train(:, 1:k), y_train, 'KernelFunction', 'linear');
    mdl_rbf = fitcsvm(score_train(:, 1:k), y_train, 'KernelFunction', 'rbf', 'KernelScale', 'auto');
    
    acc_linear_pca(idx) = mean(predict(mdl_lin, score_test(:, 1:k)) == y_test) * 100;
    acc_rbf_pca(idx)    = mean(predict(mdl_rbf, score_test(:, 1:k)) == y_test) * 100;
end

figure('Color', 'w', 'Position', [200 200 950 420]);

subplot(1,2,1);
plot(k_list, acc_rbf_pca, '-s', 'LineWidth', 2, 'Color', [0.47 0.67 0.19], 'DisplayName', 'RBF Kernel SVM'); hold on;
plot(k_list, acc_linear_pca, '-o', 'LineWidth', 2, 'Color', [0.00 0.45 0.74], 'DisplayName', 'Linear Kernel SVM');
xlabel('Number of Principal Components (k)'); ylabel('Test Classification Accuracy (%)');
title('SVM Accuracy vs. PCA Subspace Dimension (k)');
legend('Location', 'SouthEast'); ylim([80 102]); grid on;

subplot(1,2,2);
mdl_2d = fitcsvm(score_train(:, 1:2), y_train, 'KernelFunction', 'rbf', 'KernelScale', 'auto');
x1Range = linspace(min(score_train(:,1))-1, max(score_train(:,1))+1, 200);
x2Range = linspace(min(score_train(:,2))-1, max(score_train(:,2))+1, 200);
[XX1, XX2] = meshgrid(x1Range, x2Range);
[~, gridScores] = predict(mdl_2d, [XX1(:), XX2(:)]);
contourf(XX1, XX2, reshape(gridScores(:,2), size(XX1)), [-100 0 100], 'LineColor', 'k');
colormap([0.85 0.93 1.0; 1.0 0.88 0.88]); hold on;

h = gscatter(score_test(:,1), score_test(:,2), y_test, 'br', 'os', 7);
xlabel(sprintf('PC1 (%.1f%% Variance)', explained(1)));
ylabel(sprintf('PC2 (%.1f%% Variance)', explained(2)));
title('Non-Linear RBF Decision Boundary in 2D PCA Space');
legend(h, {'Non-CKD (Test)', 'CKD (Test)'}, 'Location', 'Best'); grid on;

finalRBF = fitcsvm(X, y, 'KernelFunction', 'rbf', 'KernelScale', 'auto', 'BoxConstraint', 1, 'Standardize', true);
fprintf('\nNumber of Support Vectors (RBF SVM): %d out of %d patients\n', size(finalRBF.SupportVectors, 1), size(X, 1));

[y_pred_rbf, ~] = kfoldPredict(templates{4, 2});
figure('Color', 'w');
confusionchart(categorical(y, [1 0], ["CKD", "Non-CKD"]), ...
               categorical(y_pred_rbf, [1 0], ["CKD", "Non-CKD"]));
title('5-Fold Cross-Validated Confusion Matrix (RBF Kernel SVM)');