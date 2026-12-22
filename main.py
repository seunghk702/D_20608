import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# 한글 폰트 자동 설정 (Streamlit Cloud 리눅스 나눔폰트 & 로컬 환경 대응)
font_paths = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
    "C:/Windows/Fonts/malgun.ttf",  # 윈도우 로컬 테스트용
    "/System/Library/Fonts/AppleSDGothicNeo.ttc"  # 맥 로컬 테스트용
]
for fp in font_paths:
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
        plt.rcParams["font.family"] = fm.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

# 페이지 기본 설정
st.set_page_config(
    page_title="대기질 및 오염평가 분석 대시보드",
    page_icon="🌍",
    layout="wide"
)

# 사이드바 메뉴 구성
st.sidebar.title("🌍 분석 보고서 목차")
menu = st.sidebar.radio(
    "이동할 섹션을 선택하세요:",
    [
        "1. 개요 및 데이터 살펴보기",
        "2. 데이터 전처리 & 분할",
        "3. 심층 분석 및 시각화",
        "4. 모델 비교 및 학습 결과",
        "5. 실시간 대기질 예측기"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**데이터 출처**\n\n"
    "[Kaggle: Air Quality and Pollution Assessment]"
    "(https://www.kaggle.com/datasets/mujtabamatin/air-quality-and-pollution-assessment)"
)

# 데이터 로드 및 전처리 캐싱
@st.cache_data
def load_and_process_data():
    df = pd.read_csv("대기질 및 오염평가.csv")
    cond_neg = (df['PM10'] < 0) | (df['SO2'] < 0) | (df['PM2.5'] < 0) | (df['NO2'] < 0) | (df['CO'] < 0)
    cond_hum = df['Humidity'] > 100
    df_clean = df[~(cond_neg | cond_hum)].copy()
    return df, df_clean, cond_neg.sum(), cond_hum.sum(), (cond_neg & cond_hum).sum()

# 모델 학습 캐싱
@st.cache_resource
def train_models(df_clean):
    X = df_clean.drop('Air Quality', axis=1)
    y = df_clean['Air Quality']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # 1. 다항 로지스틱 회귀
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train_s, y_train)
    log_train_acc = accuracy_score(y_train, log_reg.predict(X_train_s))
    log_test_pred = log_reg.predict(X_test_s)
    log_test_acc = accuracy_score(y_test, log_test_pred)
    log_f1 = f1_score(y_test, log_test_pred, average='macro')
    
    # 2. 선형 회귀 (비교용)
    grade_map = {'Good': 0, 'Moderate': 1, 'Poor': 2, 'Hazardous': 3}
    inv_map = {0: 'Good', 1: 'Moderate', 2: 'Poor', 3: 'Hazardous'}
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_s, y_train.map(grade_map))
    lin_pred_num = np.clip(np.round(lin_reg.predict(X_test_s)), 0, 3).astype(int)
    lin_pred = pd.Series(lin_pred_num).map(inv_map)
    lin_test_acc = accuracy_score(y_test, lin_pred)
    lin_f1 = f1_score(y_test, lin_pred, average='macro')
    
    # 3. 랜덤 포레스트 (변수 중요도 계산용)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    importances = pd.Series(rf.feature_importances_ * 100, index=X.columns).sort_values(ascending=True)
    
    return {
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "scaler": scaler, "log_reg": log_reg,
        "log_train_acc": log_train_acc, "log_test_acc": log_test_acc, "log_f1": log_f1,
        "log_test_pred": log_test_pred,
        "lin_test_acc": lin_test_acc, "lin_f1": lin_f1,
        "importances": importances
    }

# 데이터 불러오기
try:
    df_raw, df_clean, neg_cnt, hum_cnt, overlap_cnt = load_and_process_data()
    model_data = train_models(df_clean)
except FileNotFoundError:
    st.error("🚨 '대기질 및 오염평가.csv' 파일을 찾을 수 없습니다. main.py와 같은 폴더에 CSV 파일을 넣어주세요.")
    st.stop()

# ==========================================
# 1. 개요 및 데이터 살펴보기
# =================================
