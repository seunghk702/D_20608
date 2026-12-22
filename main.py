import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
import seaborn as sns
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# 페이지 기본 설정 (항상 가장 먼저 실행)
st.set_page_config(
    page_title="대기질 및 오염평가 분석 대시보드",
    page_icon="🌍",
    layout="wide"
)

# 한글 폰트 자동 설정 (Streamlit Cloud 나눔폰트 & 로컬 환경 대응)
font_paths = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc"
]
for fp in font_paths:
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
        plt.rcParams["font.family"] = fm.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

# 사이드바 메뉴 구성
st.sidebar.title("🌍 분석 보고서 목차")
MENU_ITEMS = [
    "1. 개요 및 데이터 살펴보기",
    "2. 데이터 전처리 & 분할",
    "3. 심층 분석 및 시각화",
    "4. 모델 비교 및 학습 결과",
    "5. 실시간 대기질 예측기"
]
menu = st.sidebar.radio("이동할 섹션을 선택하세요:", MENU_ITEMS)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**데이터 출처**\n\n"
    "[Kaggle: Air Quality and Pollution Assessment]"
    "(https://www.kaggle.com/datasets/mujtabamatin/air-quality-and-pollution-assessment)"
)

# CSV 파일 자동 탐색 및 데이터 로드
@st.cache_data
def load_and_process_data():
    csv_files = glob.glob("*.csv")
    target_file = None
    
    # 우선순위: '대기질'이 포함된 파일 -> 없으면 아무 csv나 첫 번째 파일
    for f in csv_files:
        if "대기질" in f and "훈련" not in f and "시험" not in f:
            target_file = f
            break
    if target_file is None and csv_files:
        target_file = csv_files[0]
    if target_file is None:
        raise FileNotFoundError("저장소 폴더에 CSV 파일이 없습니다.")
        
    df = pd.read_csv(target_file)
    cond_neg = (df['PM10'] < 0) | (df['SO2'] < 0) | (df['PM2.5'] < 0) | (df['NO2'] < 0) | (df['CO'] < 0)
    cond_hum = df['Humidity'] > 100
    df_clean = df[~(cond_neg | cond_hum)].copy()
    return target_file, df, df_clean, int(cond_neg.sum()), int(cond_hum.sum()), int((cond_neg & cond_hum).sum())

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
        "X_train": X
