"""
光伏热斑I-V曲线特征检测系统
基于机器学习的热斑早期诊断

作者：为东北大学创新训练项目定制
功能：检测I-V曲线的拐点、斜率等特征，实现热斑故障诊断
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.interpolate import UnivariateSpline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class IVCurveFeatureExtractor:
    """I-V曲线特征提取器"""
    
    def __init__(self):
        self.features = {}
    
    def extract_features(self, voltage, current):
        """
        从I-V曲线中提取特征
        
        参数:
            voltage: 电压数组
            current: 电流数组
        
        返回:
            特征字典
        """
        # 数据清洗：去除NaN和无穷大
        valid = np.isfinite(voltage) & np.isfinite(current)
        voltage = voltage[valid]
        current = current[valid]
        
        if len(voltage) < 2:
            raise ValueError("有效数据点不足，无法提取特征")
        
        # 确保电压严格递增（按电压排序）
        sort_idx = np.argsort(voltage)
        voltage = voltage[sort_idx]
        current = current[sort_idx]
        
        # 去除重复的电压点（如果有）
        _, unique_idx = np.unique(voltage, return_index=True)
        voltage = voltage[unique_idx]
        current = current[unique_idx]
        
        if len(voltage) < 2:
            raise ValueError("去重后数据点不足")
        
        features = {}
        
        # 1. 基本特征
        features['Isc'] = current[0]  # 短路电流
        features['Voc'] = voltage[-1]  # 开路电压
        features['Pmax'] = np.max(voltage * current)  # 最大功率
        
        # 2. 检测拐点（一阶导数的极值点）
        # 计算dI/dV
        dI_dV = np.gradient(current, voltage)
        
        # 平滑处理
        dI_dV_smooth = signal.savgol_filter(dI_dV, window_length=5, polyorder=2)
        
        # 找到导数变化最大的点（拐点）
        d2I_dV2 = np.gradient(dI_dV_smooth, voltage)
        inflection_indices = signal.find_peaks(-np.abs(d2I_dV2), distance=5)[0]
        
        features['num_inflections'] = len(inflection_indices)  # 拐点数量
        
        if len(inflection_indices) > 0:
            features['first_inflection_V'] = voltage[inflection_indices[0]]
            features['first_inflection_I'] = current[inflection_indices[0]]
        else:
            features['first_inflection_V'] = 0
            features['first_inflection_I'] = 0
        
        # 3. 斜率特征
        # 将曲线分为3段，计算每段的平均斜率
        n = len(voltage)
        segment_size = n // 3
        
        slopes = []
        for i in range(3):
            start_idx = i * segment_size
            end_idx = (i + 1) * segment_size if i < 2 else n
            if end_idx > start_idx + 1:
                slope = (current[end_idx-1] - current[start_idx]) / (voltage[end_idx-1] - voltage[start_idx])
                slopes.append(slope)
            else:
                slopes.append(0)
        
        features['slope_segment1'] = slopes[0]  # 低压段斜率
        features['slope_segment2'] = slopes[1]  # 中压段斜率
        features['slope_segment3'] = slopes[2]  # 高压段斜率
        
        # 4. 曲线形状特征
        # 填充因子
        ff = features['Pmax'] / (features['Isc'] * features['Voc']) if (features['Isc'] * features['Voc']) > 0 else 0
        features['fill_factor'] = ff
        
        # 曲线凹凸性（通过二阶导数的符号）
        convexity_ratio = np.sum(d2I_dV2 < 0) / len(d2I_dV2)
        features['convexity_ratio'] = convexity_ratio
        
        # 5. 台阶特征（热斑典型特征）
        # 检测电流的突变
        current_diff = np.abs(np.diff(current))
        step_threshold = np.mean(current_diff) + 2 * np.std(current_diff)
        step_indices = np.where(current_diff > step_threshold)[0]
        features['num_steps'] = len(step_indices)
        
        return features


class PVHotspotDetector:
    """光伏热斑检测器"""
    
    def __init__(self):
        self.feature_extractor = IVCurveFeatureExtractor()
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
    
    def generate_synthetic_data(self, n_samples=500):
        """
        生成合成的I-V曲线数据用于训练
        
        参数:
            n_samples: 每种类型的样本数量
        
        返回:
            X: 特征矩阵
            y: 标签数组（0=正常, 1=轻微热斑, 2=严重热斑）
        """
        print("正在生成合成训练数据...")
        
        X_list = []
        y_list = []
        
        # 1. 正常曲线
        for _ in range(n_samples):
            V = np.linspace(0, 40, 100)  # 电压范围0-40V
            I0 = 8 + np.random.uniform(-0.5, 0.5)  # 短路电流约8A
            V0 = 40 + np.random.uniform(-2, 2)  # 开路电压约40V
            
            # 理想的指数衰减曲线
            I = I0 * (1 - np.exp((V - V0) / 5))
            I = np.clip(I, 0, I0)
            
            # 添加噪声
            I += np.random.normal(0, 0.05, len(I))
            
            features = self.feature_extractor.extract_features(V, I)
            X_list.append(list(features.values()))
            y_list.append(0)  # 标签0：正常
        
        # 2. 轻微热斑（单个拐点，轻微台阶）
        for _ in range(n_samples):
            V = np.linspace(0, 40, 100)
            I0 = 8 + np.random.uniform(-0.5, 0.5)
            V0 = 40 + np.random.uniform(-2, 2)
            
            # 在中段产生一个台阶
            step_pos = int(len(V) * 0.4)
            step_height = np.random.uniform(0.3, 0.8)  # 轻微台阶
            
            I = I0 * (1 - np.exp((V - V0) / 5))
            I[step_pos:] -= step_height
            I = np.clip(I, 0, I0)
            
            I += np.random.normal(0, 0.05, len(I))
            
            features = self.feature_extractor.extract_features(V, I)
            X_list.append(list(features.values()))
            y_list.append(1)  # 标签1：轻微热斑
        
        # 3. 严重热斑（多个拐点，明显台阶）
        for _ in range(n_samples):
            V = np.linspace(0, 40, 100)
            I0 = 8 + np.random.uniform(-0.5, 0.5)
            V0 = 40 + np.random.uniform(-2, 2)
            
            # 在多个位置产生台阶
            I = I0 * (1 - np.exp((V - V0) / 5))
            
            step_pos1 = int(len(V) * 0.3)
            step_pos2 = int(len(V) * 0.6)
            step_height1 = np.random.uniform(1.0, 2.0)
            step_height2 = np.random.uniform(0.8, 1.5)
            
            I[step_pos1:] -= step_height1
            I[step_pos2:] -= step_height2
            I = np.clip(I, 0, I0)
            
            I += np.random.normal(0, 0.08, len(I))
            
            features = self.feature_extractor.extract_features(V, I)
            X_list.append(list(features.values()))
            y_list.append(2)  # 标签2：严重热斑
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        print(f"生成完成：{len(X)}个样本")
        return X, y
    
    def train(self, X, y):
        """训练分类器"""
        print("\n开始训练模型...")
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 训练
        self.classifier.fit(X_train, y_train)
        self.is_trained = True
        
        # 评估
        y_pred = self.classifier.predict(X_test)
        accuracy = np.mean(y_pred == y_test)
        
        print(f"训练完成！测试集准确率: {accuracy*100:.2f}%")
        print("\n详细分类报告:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['正常', '轻微热斑', '严重热斑']))
        
        return accuracy
    
    def predict(self, voltage, current):
        """
        预测给定I-V曲线的状态
        
        参数:
            voltage: 电压数组
            current: 电流数组
        
        返回:
            prediction: 预测结果（0=正常, 1=轻微热斑, 2=严重热斑）
            probability: 预测概率
            features: 提取的特征
        """
        if not self.is_trained:
            raise Exception("模型尚未训练！请先调用train()方法")
        
        # 提取特征
        features = self.feature_extractor.extract_features(voltage, current)
        X = np.array([list(features.values())])
        
        # 预测
        prediction = self.classifier.predict(X)[0]
        probability = self.classifier.predict_proba(X)[0]
        
        return prediction, probability, features
    
    def visualize_curve(self, voltage, current, prediction=None, save_path=None):
        """
        可视化I-V曲线及其特征
        
        参数:
            voltage: 电压数组
            current: 电流数组
            prediction: 预测结果（可选）
            save_path: 保存路径（可选）
        """
        # 数据清洗：去除NaN和无穷大
        valid = np.isfinite(voltage) & np.isfinite(current)
        voltage = voltage[valid]
        current = current[valid]
        
        if len(voltage) < 5:
            print("有效数据点太少，无法可视化")
            return
        
        # 确保电压递增（排序）
        sort_idx = np.argsort(voltage)
        voltage = voltage[sort_idx]
        current = current[sort_idx]
        
        # 去除重复电压点
        _, unique_idx = np.unique(voltage, return_index=True)
        voltage = voltage[unique_idx]
        current = current[unique_idx]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. I-V曲线
        ax = axes[0, 0]
        ax.plot(voltage, current, 'b-', linewidth=2, label='I-V曲线')
        ax.set_xlabel('电压 (V)', fontsize=12)
        ax.set_ylabel('电流 (A)', fontsize=12)
        ax.set_title('I-V特性曲线', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 2. P-V曲线
        ax = axes[0, 1]
        power = voltage * current
        ax.plot(voltage, power, 'r-', linewidth=2, label='P-V曲线')
        max_power_idx = np.argmax(power)
        ax.plot(voltage[max_power_idx], power[max_power_idx], 'go', 
                markersize=10, label=f'最大功率点: {power[max_power_idx]:.2f}W')
        ax.set_xlabel('电压 (V)', fontsize=12)
        ax.set_ylabel('功率 (W)', fontsize=12)
        ax.set_title('P-V特性曲线', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 3. 一阶导数（斜率）
        ax = axes[1, 0]
        dI_dV = np.gradient(current, voltage)
        dI_dV_smooth = signal.savgol_filter(dI_dV, window_length=5, polyorder=2)
        ax.plot(voltage, dI_dV_smooth, 'g-', linewidth=2, label='dI/dV')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.set_xlabel('电压 (V)', fontsize=12)
        ax.set_ylabel('dI/dV', fontsize=12)
        ax.set_title('曲线斜率分析', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 4. 二阶导数（凹凸性）
        ax = axes[1, 1]
        d2I_dV2 = np.gradient(dI_dV_smooth, voltage)
        ax.plot(voltage, d2I_dV2, 'm-', linewidth=2, label='d²I/dV²')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        
        # 标记拐点
        inflection_indices = signal.find_peaks(-np.abs(d2I_dV2), distance=5)[0]
        if len(inflection_indices) > 0:
            ax.plot(voltage[inflection_indices], d2I_dV2[inflection_indices], 
                   'ro', markersize=8, label=f'拐点 (共{len(inflection_indices)}个)')
        
        ax.set_xlabel('电压 (V)', fontsize=12)
        ax.set_ylabel('d²I/dV²', fontsize=12)
        ax.set_title('曲线凹凸性分析', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 添加预测结果
        if prediction is not None:
            status_names = ['正常', '轻微热斑', '严重热斑']
            colors = ['green', 'orange', 'red']
            fig.suptitle(f'诊断结果: {status_names[prediction]}', 
                        fontsize=16, fontweight='bold', color=colors[prediction])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存到: {save_path}")
        
        plt.show()


def demo_usage():
    """演示如何使用系统"""
    
    print("="*60)
    print("光伏热斑I-V曲线特征检测系统")
    print("="*60)
    
    # 1. 创建检测器
    detector = PVHotspotDetector()
    
    # 2. 生成训练数据并训练
    X, y = detector.generate_synthetic_data(n_samples=300)
    detector.train(X, y)
    
    # 3. 测试：生成几条测试曲线
    print("\n" + "="*60)
    print("开始测试...")
    print("="*60)
    
    test_cases = [
        ("正常工况", 0),
        ("轻微热斑", 1),
        ("严重热斑", 2)
    ]
    
    for case_name, case_type in test_cases:
        print(f"\n测试案例: {case_name}")
        print("-"*60)
        
        # 生成测试数据
        V = np.linspace(0, 40, 100)
        I0 = 8
        V0 = 40
        
        if case_type == 0:  # 正常
            I = I0 * (1 - np.exp((V - V0) / 5))
        elif case_type == 1:  # 轻微热斑
            I = I0 * (1 - np.exp((V - V0) / 5))
            step_pos = int(len(V) * 0.4)
            I[step_pos:] -= 0.5
        else:  # 严重热斑
            I = I0 * (1 - np.exp((V - V0) / 5))
            I[int(len(V) * 0.3):] -= 1.5
            I[int(len(V) * 0.6):] -= 1.2
        
        I = np.clip(I, 0, I0)
        I += np.random.normal(0, 0.05, len(I))
        
        # 预测
        prediction, probability, features = detector.predict(V, I)
        
        status_names = ['正常', '轻微热斑', '严重热斑']
        print(f"预测结果: {status_names[prediction]}")
        print(f"置信度: 正常={probability[0]*100:.1f}%, "
              f"轻微热斑={probability[1]*100:.1f}%, "
              f"严重热斑={probability[2]*100:.1f}%")
        
        print(f"\n提取的关键特征:")
        print(f"  - 短路电流: {features['Isc']:.2f} A")
        print(f"  - 开路电压: {features['Voc']:.2f} V")
        print(f"  - 最大功率: {features['Pmax']:.2f} W")
        print(f"  - 填充因子: {features['fill_factor']:.3f}")
        print(f"  - 拐点数量: {features['num_inflections']}")
        print(f"  - 台阶数量: {features['num_steps']}")
        
        # 可视化
        detector.visualize_curve(V, I, prediction, 
                                save_path=f'/home/claude/test_case_{case_name}.png')
    
    print("\n" + "="*60)
    print("演示完成！")
    print("="*60)


if __name__ == "__main__":
    demo_usage()