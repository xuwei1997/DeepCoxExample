import numpy as np
from sklearn_pandas import DataFrameMapper
from sklearn import preprocessing
import joblib
from sklearn.utils import resample
from sklearn.model_selection import KFold, train_test_split
import torch
import torchtuples as tt
import pandas as pd
from pycox.models import CoxPH
from pycox.evaluation import EvalSurv
import os
import matplotlib.pyplot as plt

# 设置随机种子以保证结果可复现
np.random.seed(1234)
_ = torch.manual_seed(1234)

class TrainCoxExample():
    def __init__(self, model_name, csv_path, covariates_x, intervention_t, outcome_y, duration_col, log_file=None):
        """
        初始化 Cox 训练类
        :param model_name: 模型名称，用于输出文件命名
        :param csv_path: CSV 数据文件路径
        :param covariates_x: 协变量列表 (X)
        :param intervention_t: 干预变量名 (T)
        :param outcome_y: 结局变量名 (Y, e.g., 'hospital_expire_flag')
        :param duration_col: 生存时间变量名 (e.g., 'los')
        :param log_file: 自定义日志文件路径 (可选)
        """
        self.model_name = model_name
        self.csv_path = csv_path
        self.covariates_x = covariates_x
        self.intervention_t = intervention_t
        self.outcome_y = outcome_y
        self.duration_col = duration_col
        
        # 输出文件名前缀
        self.out_name = self.model_name
        
        # 获取CSV文件名(不含扩展名)用于标记
        self.csv_stem = os.path.splitext(os.path.basename(self.csv_path))[0]

        # 设置日志文件路径
        if log_file:
            self.log_file = log_file
        else:
            self.log_file = f"log-ibs-cv-{self.csv_stem}.txt"

        # 创建输出目录
        if not os.path.exists('wpath'):
            os.makedirs('wpath')
        
        # 创建图片保存目录
        self.plot_dir = os.path.join('wpath', f'plots_{self.csv_stem}')
        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir)

    def data_load(self):
        """
        加载并预处理数据
        """
        # 读取 CSV 文件
        df_train_df = pd.read_csv(self.csv_path)
        
        # 选择需要的列：协变量 X + 结局 Y + 生存时间
        # 注意：这里假设 covariates_x 中已经包含了 intervention_t，如果未包含需手动添加
        needed_cols = list(set(self.covariates_x + [self.outcome_y, self.duration_col]))
        df_train_o = df_train_df[needed_cols].copy()

        # 对协变量进行 Min-Max 归一化
        # 注意：这里只对 covariates_x 进行归一化
        x = df_train_o[self.covariates_x].values
        min_max_scaler = preprocessing.MinMaxScaler()
        x_scaled = min_max_scaler.fit_transform(x)
        
        # 更新 DataFrame 中的值为归一化后的值
        df_temp = pd.DataFrame(x_scaled, columns=self.covariates_x, index=df_train_o.index)
        df_train_o[self.covariates_x] = df_temp
        
        # 保存 scaler 以备后用
        path = os.path.join('wpath', self.out_name + '_min_max_scaler.pkl')
        joblib.dump(min_max_scaler, path)
        
        return df_train_o

    def calculate_mse_mae(self, surv, durations, events):
        """
        计算 MSE 和 MAE (仅针对发生事件的样本)
        使用生存曲线的积分面积（期望生存时间）作为预测值
        """
        times = surv.index.values
        surv_probs = surv.values
        
        # 计算预测的生存时间 (期望值) - 使用梯形法则积分
        pred_times = []
        for i in range(surv_probs.shape[1]):
            dt = np.diff(times)
            h = (surv_probs[:-1, i] + surv_probs[1:, i]) / 2.0
            area = np.sum(dt * h)
            if times[0] > 0:
                area += times[0] * 1.0 
            pred_times.append(area)
        
        pred_times = np.array(pred_times)
        
        # 仅对发生事件(events=1)的样本计算误差
        mask = events.astype(bool)
        if np.sum(mask) == 0:
            return 0.0, 0.0
            
        true_times = durations[mask]
        pred_times_censored = pred_times[mask]
        
        mse = np.mean((true_times - pred_times_censored) ** 2)
        mae = np.mean(np.abs(true_times - pred_times_censored))
        
        return mse, mae

    def train_fold(self, x_train, y_train, val, x_test, durations_test, events_test, fold_idx):
        """
        训练单个 Fold 的模型
        """
        # 构建神经网络结构
        in_features = x_train.shape[1]
        num_nodes = [32, 32]
        out_features = 1
        batch_norm = True
        dropout = 0.1
        output_bias = False
        
        net = tt.practical.MLPVanilla(in_features, num_nodes, out_features, batch_norm,
                                      dropout, output_bias=output_bias)
        
        # 初始化模型
        model = CoxPH(net, tt.optim.Adam)
        model.optimizer.set_lr(0.01)
        epochs = 50
        callbacks = [tt.callbacks.EarlyStopping()]
        verbose = False # 设置为 True 可以看到训练过程
        batch_size = 150

        # 训练模型
        model.fit(x_train, y_train, batch_size, epochs, callbacks, verbose, val_data=val,
                        val_batch_size=batch_size)

        # 评估
        _ = model.compute_baseline_hazards()
        surv = model.predict_surv_df(x_test)
        
        ev = EvalSurv(surv, durations_test, events_test, censor_surv='km')
        
        # 确保时间网格覆盖测试数据范围，用于积分计算
        time_grid = np.linspace(durations_test.min(), durations_test.max(), 100)
        
        ci = ev.concordance_td()
        ibs = ev.integrated_brier_score(time_grid)
        inbll = ev.integrated_nbll(time_grid)
        
        # 计算 MSE 和 MAE
        mse, mae = self.calculate_mse_mae(surv, durations_test, events_test)

        print(f"Fold {fold_idx}: CI={ci:.4f}, IBS={ibs:.4f}, INBLL={inbll:.4f}, MSE={mse:.4f}, MAE={mae:.4f}")

        # 绘图
        plt.figure()
        surv.iloc[:, :5].plot() # 绘制前5个样本的生存曲线
        plt.ylabel('S(t | x)')
        plt.xlabel('Time')
        plt.title(f'{self.out_name} Fold:{fold_idx} Survival')
        
        plot_filename = f"{self.out_name}_fold{fold_idx}"
        plt.savefig(os.path.join(self.plot_dir, plot_filename + ".png"))
        plt.savefig(os.path.join(self.plot_dir, plot_filename + ".pdf"))
        plt.close()

        return {
            'CI': ci, 'IBS': ibs, 'INBLL': inbll, 'MSE': mse, 'MAE': mae, 'model': model
        }

    def train_main(self):
        """
        主训练循环：加载数据 -> 5折交叉验证 -> 输出结果
        """
        # 1. 加载并处理数据
        df_train_o = self.data_load()
        
        print(f"开始训练 {self.out_name}...")
        print(f"总样本数: {len(df_train_o)}")
        
        # 2. 设置日志文件
        # log_file 已经在 __init__ 中定义
        
        if not os.path.exists(self.log_file):
            with open(self.log_file, "w", encoding='utf-8') as file:
                file.write("Model Fold CI IBS INBLL MSE MAE\n")

        # 3. 准备交叉验证
        # 重置索引，防止KFold报错
        df_train_o = df_train_o.reset_index(drop=True)
        
        kf = KFold(n_splits=5, shuffle=True, random_state=1234)
        
        fold_results = []
        
        s = self.outcome_y # 结局变量列名
        d = self.duration_col # 时间变量列名
        
        # 4. 交叉验证循环
        for fold, (train_idx_all, test_idx) in enumerate(kf.split(df_train_o)):
            # 划分 训练集/测试集
            df_train_fold_all = df_train_o.iloc[train_idx_all]
            df_test = df_train_o.iloc[test_idx]
            
            # 进一步将训练集划分为 训练集/验证集 (90/10)
            df_train, df_val = train_test_split(df_train_fold_all, test_size=0.1, random_state=1234, stratify=df_train_fold_all[s])
            
            # 训练集上采样 (处理类别不平衡)
            df_majority = df_train[df_train[s] == 0]
            df_minority = df_train[df_train[s] == 1]
            
            if len(df_minority) > 0 and len(df_majority) > 0:
                df_minority_upsampled = resample(df_minority,
                                                 replace=True,
                                                 n_samples=len(df_majority),
                                                 random_state=123)
                df_train_upsampled = pd.concat([df_majority, df_minority_upsampled])
                df_train_upsampled = df_train_upsampled.sample(frac=1).reset_index(drop=True)
            else:
                df_train_upsampled = df_train
            
            # 特征转换 (使用 DataFrameMapper 格式化输入)
            # 这里 covariates_x 已经是归一化过的了，所以这里主要是为了转换成 numpy array 格式
            leave = [(col, None) for col in self.covariates_x]
            x_mapper = DataFrameMapper(leave)
            
            x_train = x_mapper.fit_transform(df_train_upsampled).astype('float32')
            x_val = x_mapper.transform(df_val).astype('float32')
            x_test = x_mapper.transform(df_test).astype('float32')
            
            # 准备标签 (Time, Event)
            get_target = lambda df: (df[d].values, df[s].values)
            y_train = get_target(df_train_upsampled)
            y_val = get_target(df_val)
            durations_test, events_test = get_target(df_test)
            val_data = x_val, y_val
            
            # 执行训练
            res = self.train_fold(x_train, y_train, val_data, x_test, durations_test, events_test, fold)
            fold_results.append(res)
            
            # 写入 Fold 日志
            with open(self.log_file, "a", encoding='utf-8') as file:
                file.write(f"{self.out_name} Fold:{fold} CI:{res['CI']:.4f} IBS:{res['IBS']:.4f} INBLL:{res['INBLL']:.4f} MSE:{res['MSE']:.4f} MAE:{res['MAE']:.4f}\n")
        
        # 5. 计算并输出统计结果
        metrics = ['CI', 'IBS', 'INBLL', 'MSE', 'MAE']
        stats = {}
        for m in metrics:
            vals = [r[m] for r in fold_results]
            stats[f'{m}_mean'] = np.mean(vals)
            stats[f'{m}_std'] = np.std(vals)
        
        # 找到最佳 Fold
        best_fold_idx = np.argmax([r['CI'] for r in fold_results])
        best_res = fold_results[best_fold_idx]
        
        print(f"Results: CI={stats['CI_mean']:.4f}±{stats['CI_std']:.4f}, IBS={stats['IBS_mean']:.4f}±{stats['IBS_std']:.4f}")
        print(f"Best Fold: {best_fold_idx} with CI={best_res['CI']:.4f}")
        
        # 写入汇总日志
        summary_log_file = f"log-ibs-cv-summary-{self.csv_stem}.txt"
        if not os.path.exists(summary_log_file):
             with open(summary_log_file, "w", encoding='utf-8') as file:
                file.write("Summary Log\n")

        with open(summary_log_file, "a", encoding='utf-8') as file:
            file.write(f"{self.out_name} ")
            for m in metrics:
                file.write(f"{m}:{stats[f'{m}_mean']:.4f}±{stats[f'{m}_std']:.4f} ")
            file.write(f"BestFold:{best_fold_idx}\n")


if __name__ == '__main__':
    # ==========================================
    # 1. 明确定义变量
    # ==========================================
    csv_file = 'eICU-CRD.csv'  # 数据集路径
    
    # 结局变量 Y (Outcome) （是否死亡）
    outcome_Y = 'hospital_expire_flag'
    
    # 生存时间变量 (Duration) （生存时间）
    duration_col = 'los'
    
    # 干预变量 T (Intervention/Treatment)
    intervention_T = 'bicarbonate'

    # 自定义日志文件名
    log_file='my_custom_log.txt'
    
    # 协变量 X (Covariates)
    # 这里我们动态读取列名，排除结局和时间变量，作为协变量列表
    # 实际使用中，你也可以手动指定一个列表，例如：
    # covariates_X = ['age', 'gender', 'bicarbonate', ...]
    
    # 为了演示，我们先读取一行数据来获取列名
    if os.path.exists(csv_file):
        df_temp = pd.read_csv(csv_file, nrows=1)
        # 排除 结局变量 和 生存时间变量
        covariates_X = [c for c in df_temp.columns if c not in [outcome_Y, duration_col]]
        
        # 确保干预变量 T 也在协变量列表 X 中 (如果模型需要将其作为特征)
        if intervention_T in df_temp.columns and intervention_T not in covariates_X:
            covariates_X.append(intervention_T)
            
        print(f"检测到的协变量 X (共{len(covariates_X)}个): {covariates_X}")
        print(f"干预变量 T: {intervention_T}")
        print(f"结局变量 Y: {outcome_Y}")
        
        # ==========================================
        # 2. 实例化并运行训练
        # ==========================================
        # 实例化训练类
        # 您可以在这里传入 log_file 参数来自定义日志文件路径
        trainer = TrainCoxExample(
            model_name='Bicarbonate_Model',
            csv_path=csv_file,
            covariates_x=covariates_X,
            intervention_t=intervention_T,
            outcome_y=outcome_Y,
            duration_col=duration_col,
            log_file=log_file # 示例：自定义日志文件
        )
        
        # 开始训练
        trainer.train_main()
    else:
        print(f"错误: 找不到文件 {csv_file}，请确保文件路径正确。")
