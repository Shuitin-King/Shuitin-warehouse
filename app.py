import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import dashscope
from dashscope import Generation

# ==========================================
# 1. 导入你的机器学习特征提取器
# ==========================================
try:
    from pv_hotspot_detection import IVCurveFeatureExtractor
    detector = IVCurveFeatureExtractor()
except ImportError:
    st.error("❌ 找不到关键文件：请确保文件夹里有 pv_hotspot_detection.py")
    st.stop()

# ==========================================
# 2. 全新视觉风格：阳光科技主题
# ==========================================
st.set_page_config(page_title="PV-Pulse AI", layout="wide")

st.markdown("""
    <style>
    /* ========== 全局背景与字体 ========== */
    .stApp {
        background-color: #F4F7FC;
        color: #2C3E50;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* 主标题样式 */
    h1, h2, h3 {
        color: #1A5F6E !important;
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    
    /* 侧边栏背景 */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    
    /* 卡片容器 (指标卡片) */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px 16px;
        box-shadow: 0 4px 6px -2px rgba(0, 0, 0, 0.05);
        transition: all 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #0D9488;
        box-shadow: 0 8px 12px -4px rgba(13, 148, 136, 0.08);
    }
    
    /* 指标标签文字 */
    div[data-testid="stMetric"] label {
        color: #64748B !important;
        font-weight: 500;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.3px;
    }
    
    /* 指标数值文字 */
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #1A5F6E !important;
        font-weight: 700;
        font-size: 2rem;
    }

    /* 聊天消息气泡 */
    .stChatMessage {
        background-color: #FFFFFF;
        border-radius: 16px;
        padding: 16px;
        margin: 12px 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
        border: 1px solid #EDF2F7;
    }
    
    /* 用户消息特殊处理 */
    .stChatMessage [data-testid="chatAvatarIcon-user"] + div {
        background-color: #E6F7F5;
        border-left: 4px solid #0D9488;
    }

    /* 按钮样式 */
    .stButton > button {
        background-color: #0D9488;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
        transition: all 0.2s;
        box-shadow: 0 2px 4px rgba(13, 148, 136, 0.2);
    }
    .stButton > button:hover {
        background-color: #0F766E;
        box-shadow: 0 6px 10px rgba(13, 148, 136, 0.25);
        transform: translateY(-1px);
    }
    
    /* 文件上传区域 */
    .stFileUploader > div {
        border: 2px dashed #CBD5E1;
        border-radius: 12px;
        background-color: #FAFDFF;
        padding: 20px;
    }
    .stFileUploader > div:hover {
        border-color: #0D9488;
        background-color: #F0F9F7;
    }

    /* 聊天输入框 */
    .stChatInput textarea {
        border-radius: 24px !important;
        border: 1px solid #E2E8F0 !important;
        background-color: #FFFFFF;
        padding: 12px 18px !important;
    }
    .stChatInput textarea:focus {
        border-color: #0D9488 !important;
        box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.15) !important;
    }
    
    /* 下载按钮、小标签等优化 */
    .stDownloadButton > button {
        background-color: transparent;
        color: #0D9488;
        border: 1px solid #0D9488;
        border-radius: 8px;
    }
    .stDownloadButton > button:hover {
        background-color: #0D9488;
        color: white;
    }
    
    /* 表格样式 */
    .stDataFrame {
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 3. API 配置与会话初始化
# ==========================================
dashscope.api_key = "sk-652f2f82b78c4e06bab2b23ade3c4ae7"

if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# 4. 界面布局
# ==========================================
st.title("⚡ PV-PULSE AI 专家诊断舱")

# 侧边栏控制台
with st.sidebar:
    st.title("🕹️ 控制台")
    uploaded_file = st.file_uploader("📂 上传数据 (CSV)", type="csv")
    if st.button("🗑️ 清空对话记录"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    st.caption("💡 提示：上传包含 `voltage` 和 `current` 列的 CSV 文件")

# 主区域分为左右两列
col_left, col_right = st.columns([1.2, 0.8])

# ==========================================
# 左侧：机器学习分析与可视化
# ==========================================
with col_left:
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # ----- 智能识别列名 -----
            v_col = None
            i_col = None
            if 'voltage' in df.columns and 'current' in df.columns:
                v_col, i_col = 'voltage', 'current'
            elif 'Voltage' in df.columns and 'Current' in df.columns:
                v_col, i_col = 'Voltage', 'Current'
            elif 'V' in df.columns and 'I' in df.columns:
                v_col, i_col = 'V', 'I'
            else:
                st.error("❌ CSV 必须包含 'voltage'/'current' 或 'V'/'I' 列")
                st.stop()
            
            v = df[v_col].values
            i = df[i_col].values
            
            # 数据清洗
            valid = np.isfinite(v) & np.isfinite(i)
            v, i = v[valid], i[valid]
            if len(v) < 5:
                st.error("❌ 有效数据点太少，无法分析")
                st.stop()
            
            # ----- 特征提取 -----
            features = detector.extract_features(v, i)
            
            # 修正：从特征字典中正确获取 fill_factor
            ff = features.get('fill_factor', 0.85)
            steps = features.get('num_inflections', 0)
            
            # 简单状态判定
            if ff > 0.8:
                status = "✅ 运行正常"
            elif ff > 0.6:
                status = "⚠️ 轻微热斑"
            else:
                status = "🔥 严重热斑"
            
            # ----- 霓虹仪表盘（三个指标卡）-----
            m1, m2, m3 = st.columns(3)
            m1.metric("填充因子 (FF)", f"{ff:.3f}")
            m2.metric("诊断状态", status)
            m3.metric("拐点数量", f"{steps} 个")
            
            # ----- 亮色曲线图（光伏青绿风格）-----
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.set_facecolor('#FFFFFF')
            fig.patch.set_facecolor('#FFFFFF')
            ax.plot(v, i, color='#0284C7', lw=2.5, label='I-V 特性曲线')
            ax.fill_between(v, 0, i, color='#0284C7', alpha=0.1)
            ax.set_xlabel('电压 (V)', color='#2C3E50')
            ax.set_ylabel('电流 (A)', color='#2C3E50')
            ax.tick_params(colors='#2C3E50')
            ax.grid(True, linestyle='--', alpha=0.3, color='#94A3B8')
            ax.set_title("机器学习实时扫描流", color='#1A5F6E', fontweight='bold')
            for spine in ax.spines.values():
                spine.set_edgecolor('#E2E8F0')
            st.pyplot(fig)
            
            # ----- 自动生成第一条 AI 诊断（如果对话为空）-----
            if not st.session_state.messages:
                intro_msg = (
                    f"我是 AI 运维专家。根据上传数据，**填充因子 (FF) = {ff:.3f}**，"
                    f"诊断为 **{status}**。检测到 **{steps}** 个拐点。"
                    f"请随时向我提问关于维护或数据细节！"
                )
                st.session_state.messages.append({"role": "assistant", "content": intro_msg})
                
        except Exception as e:
            st.error(f"处理文件时出错: {str(e)}")
    else:
        st.info("👈 请从左侧上传 CSV 文件开始诊断")

# ==========================================
# 右侧：AI 实时对话窗
# ==========================================
with col_right:
    st.subheader("💬 AI 实时问诊")
    chat_container = st.container(height=500)
    
    # 渲染历史消息
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
    
    # 输入框
    if prompt := st.chat_input("询问关于热斑的维护建议..."):
        # 显示用户消息
        with chat_container:
            with st.chat_message("user"):
                st.write(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # 调用大模型生成回复
        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("AI 正在思考..."):
                    try:
                        response = Generation.call(
                            model='qwen-turbo',
                            messages=[
                                {'role': 'system', 'content': '你是一位资深光伏运维专家，擅长用通俗比喻解释技术问题，回答要专业、简洁、实用。'}
                            ] + st.session_state.messages,
                            result_format='message'
                        )
                        if response.status_code == 200:
                            ans = response.output.choices[0].message.content
                        else:
                            ans = f"❌ AI 调用失败，错误码：{response.code}"
                    except Exception as e:
                        ans = f"❌ AI 服务异常：{str(e)}"
                    st.write(ans)
        st.session_state.messages.append({"role": "assistant", "content": ans})