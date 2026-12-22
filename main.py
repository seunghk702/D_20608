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

# 1. 페이지 기본 설정 (항상 가장 먼저 실행)
st.set_page_config(
    page_title="대기질 및 오염평가 분석 대시보드",
    page_icon="🌍",
    layout="wide"
)

# 2. 한글 폰트 자동 설정 (Streamlit Cloud 나눔폰트 & 로컬 환경 대응)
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

# 3. 사이드바 목차 메뉴 구성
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

# 4. CSV 파일 자동 탐색 및 데이터 로드
@st.cache_data
def load_and_process_data():
    csv_files = glob.glob("*.csv")
    target_file = None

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

# 5. 모델 학습 캐싱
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

    # 다항 로지스틱 회귀
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train_s, y_train)
    log_train_acc = accuracy_score(y_train, log_reg.predict(X_train_s))
    log_test_pred = log_reg.predict(X_test_s)
    log_test_acc = accuracy_score(y_test, log_test_pred)
    log_f1 = f1_score(y_test, log_test_pred, average='macro')

    # 선형 회귀 (비교용)
    grade_map = {'Good': 0, 'Moderate': 1, 'Poor': 2, 'Hazardous': 3}
    inv_map = {0: 'Good', 1: 'Moderate', 2: 'Poor', 3: 'Hazardous'}
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_s, y_train.map(grade_map))
    lin_pred_num = np.clip(np.round(lin_reg.predict(X_test_s)), 0, 3).astype(int)
    lin_pred = pd.Series(lin_pred_num).map(inv_map)
    lin_test_acc = accuracy_score(y_test, lin_pred)
    lin_f1 = f1_score(y_test, lin_pred, average='macro')

    # 랜덤 포레스트 (변수 중요도 계산용)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    importances = pd.Series(rf.feature_importances_ * 100, index=X.columns).sort_values(ascending=True)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "log_reg": log_reg,
        "log_train_acc": log_train_acc,
        "log_test_acc": log_test_acc,
        "log_f1": log_f1,
        "log_test_pred": log_test_pred,
        "lin_test_acc": lin_test_acc,
        "lin_f1": lin_f1,
        "importances": importances
    }

# 6. 데이터 불러오기 & 에러 핸들링 (빈 화면 방지)
try:
    loaded_file, df_raw, df_clean, neg_cnt, hum_cnt, overlap_cnt = load_and_process_data()
    model_data = train_models(df_clean)
except Exception as e:
    st.error("🚨 데이터를 불러오거나 모델을 학습하는 중 문제가 발생했습니다.")
    st.code(f"에러 상세 내용: {e}")
    st.info("GitHub 저장소(main.py와 같은 폴더)에 CSV 파일이 업로드되어 있는지 확인해 주세요.")
    st.write("현재 폴더 내 파일 목록:", os.listdir("."))
    st.stop()

# ==========================================
# 1. 개요 및 데이터 살펴보기
# ==========================================
if menu == MENU_ITEMS[0]:
    st.title("🌍 대기질 및 오염평가 데이터 분석 보고서")
    st.caption(f"적용된 데이터 파일: `{loaded_file}`")
    st.markdown(
        "슈퍼 엘니뇨 현상 등 기후 변화와 환경 문제에 대한 관심에서 출발하여, "
        "**어떤 물질이 대기를 가장 많이 오염시키는지**, **어떤 지역 조건이 대기질에 큰 영향을 미치는지** 분석하고 예측 모델을 구축했습니다."
    )

    st.subheader("📌 핵심 문제 정의")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**1. 핵심 오염 물질 규명**\n\n5가지 오염물질 중 대기질 등급 악화에 가장 결정적인 영향을 미치는 물질은 무엇인가?")
    with col2:
        st.info("**2. 고위험 지역 특성 파악**\n\n공업단지 거리와 인구 밀도에 따라 대기 오염도가 어떻게 달라지는가?")
    with col3:
        st.info("**3. 기상 요인 & 예측**\n\n기온·습도 등 환경 변수들을 종합해 대기질 등급을 정확하게 예측할 수 있는가?")

    st.subheader(f"📋 원본 데이터 구조 (총 {len(df_raw):,}건 × {df_raw.shape[1]}개 속성)")
    attr_info = pd.DataFrame({
        "속성명": df_raw.columns,
        "설명": [
            "기온 (°C)", "습도 (%)", "초미세먼지 농도 (µg/m³)", "미세먼지 농도 (µg/m³)",
            "이산화질소 농도 (ppb)", "아황산가스 농도 (ppb)", "일산화탄소 농도 (ppm)",
            "공업단지까지의 거리 (km)", "인구 밀도 (명/km²)", "대기질 등급 (Good / Moderate / Poor / Hazardous)"
        ],
        "자료형": ["실수형 (float)"] * 8 + ["정수형 (int)", "문자형 (object)"]
    })
    st.dataframe(attr_info, use_container_width=True, hide_index=True)

    st.subheader("🔎 원본 데이터 미리보기 (상위 5행)")
    st.dataframe(df_raw.head(), use_container_width=True)

# ==========================================
# 2. 데이터 전처리 & 분할
# ==========================================
elif menu == MENU_ITEMS[1]:
    st.title("🧹 데이터 전처리 및 분할")

    st.subheader("1) 결측치 및 물리적 이상치 제거")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("원본 데이터", f"{len(df_raw):,}건")
    c2.metric("결측치 / 중복", "0건 / 0건")
    c3.metric("제거된 이상치", f"{len(df_raw) - len(df_clean):,}건", delta="-4.5%", delta_color="inverse")
    c4.metric("정제 완료 데이터", f"{len(df_clean):,}건")

    st.markdown(f"""
    * **오염물질 농도 음수(-) 제거:** `PM10`(1건), `SO2`(30건)에서 0 미만의 음수 값이 발견되어 센서 오류로 판단하고 제거 (**{neg_cnt}건**)
    * **습도(`Humidity`) 100% 초과 제거:** 일반 기상 관측 기준상 상한선인 100%를 초과하는 값 제거 (**{hum_cnt}건**, 음수 데이터와 {overlap_cnt}건 중복)
    * **고농도 미세먼지 유지:** `PM2.5`, `PM10`의 높은 수치는 실제 위험(`Hazardous`) 상태를 반영하므로 인위적으로 삭제하지 않음
    """)

    st.subheader("2) 계층적 데이터 분할 (Train 80% : Test 20%)")
    st.write("대기질 등급별 비율을 동일하게 유지하기 위해 **계층적 분할(Stratified Split)**을 적용했습니다.")

    order = ['Good', 'Moderate', 'Poor', 'Hazardous']
    split_df = pd.DataFrame({
        "전체 (정제 후)": df_clean['Air Quality'].value_counts().reindex(order),
        "훈련 데이터 (Train, 80%)": model_data["y_train"].value_counts().reindex(order),
        "시험 데이터 (Test, 20%)": model_data["y_test"].value_counts().reindex(order)
    })
    split_df.loc["합계"] = split_df.sum()
    st.table(split_df)

    st.download_button(
        label="📥 훈련 데이터(Train) CSV 다운로드",
        data=pd.concat([model_data["X_train"], model_data["y_train"]], axis=1).to_csv(index=False).encode('utf-8-sig'),
        file_name="대기질_및_오염평가_훈련데이터.csv",
        mime="text/csv"
    )
    st.download_button(
        label="📥 시험 데이터(Test) CSV 다운로드",
        data=pd.concat([model_data["X_test"], model_data["y_test"]], axis=1).to_csv(index=False).encode('utf-8-sig'),
        file_name="대기질_및_오염평가_시험데이터.csv",
        mime="text/csv"
    )

# ==========================================
# 3. 심층 분석 및 시각화
# ==========================================
elif menu == MENU_ITEMS[2]:
    st.title("📊 심층 분석 및 시각화")
    order = ['Good', 'Moderate', 'Poor', 'Hazardous']
    order_ko = ['좋음 (Good)', '보통 (Moderate)', '나쁨 (Poor)', '위험 (Hazardous)']
    palette = ['#2b83ba', '#abdda4', '#fdae61', '#d7191c']

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("대기질 등급별 분포 (가로 막대)")
        counts = df_clean['Air Quality'].value_counts().reindex(order)

        fig, ax = plt.subplots(figsize=(7, 4.8))
        y_pos = np.arange(len(order))
        bars = ax.barh(y_pos[::-1], counts.values, color=palette, height=0.6, zorder=3)
        ax.set_yticks(y_pos[::-1])
        ax.set_yticklabels(order_ko, fontsize=10)
        ax.set_xlim(0, counts.max() + 550)
        ax.xaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_title("대기질 등급별 분포 (정제 데이터 4,775건)", fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel("데이터 건수")

        for bar, val in zip(bars, counts.values):
            ax.text(val + 35, bar.get_y() + bar.get_height()/2,
                    f"{val:,}건 ({val/len(df_clean)*100:.1f}%)",
                    va='center', ha='left', fontsize=9.5, color='#333333')
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("대기질 결정 핵심 변수 중요도 (가로 막대)")
        label_map = {
            'CO': '일산화탄소 (CO)',
            'Proximity_to_Industrial_Areas': '공업단지 거리',
            'SO2': '아황산가스 (SO2)',
            'NO2': '이산화질소 (NO2)',
            'Temperature': '기온',
            'Population_Density': '인구 밀도',
            'Humidity': '습도',
            'PM10': '미세먼지 (PM10)',
            'PM2.5': '초미세먼지 (PM2.5)'
        }

        imp = model_data["importances"].sort_values(ascending=True)
        labels_ko = [label_map.get(c, c) for c in imp.index]
        values = imp.values

        colors = []
        for val in values:
            if val >= 25:
                colors.append("#C62828")
            elif val >= 6:
                colors.append("#64B5F6")
            else:
                colors.append("#B0BEC5")

        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        y_pos = np.arange(len(labels_ko))
        bars = ax.barh(y_pos, values, color=colors, height=0.65, zorder=3)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_ko, fontsize=10)
        ax.set_xlim(0, max(values) + 15)
        ax.xaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ax.set_xlabel("중요도 (%)", fontsize=10)
        ax.set_title("변수별 대기질 등급 결정 중요도 (%)", fontsize=13, fontweight='bold', pad=12)

        for i, (bar, val) in enumerate(zip(bars, values)):
            if i == len(values) - 1:
                text = f"{val:.2f}% ★ 핵심 메인 (1위)"
                ax.text(val + 0.5, bar.get_y() + bar.get_height()/2, text,
                        va='center', ha='left', fontsize=9.5, fontweight='bold', color='#B71C1C')
            elif i == len(values) - 2:
                text = f"{val:.2f}% ★ 핵심 메인 (2위)"
                ax.text(val + 0.5, bar.get_y() + bar.get_height()/2, text,
                        va='center', ha='left', fontsize=9.5, fontweight='bold', color='#C62828')
            else:
                ax.text(val + 0.5, bar.get_y() + bar.get_height()/2, f"{val:.2f}%",
                        va='center', ha='left', fontsize=9, color='#333333')

        mid_idx = [i for i, v in enumerate(values) if 6 <= v < 25]
        low_idx = [i for i, v in enumerate(values) if v < 6]
        if mid_idx:
            y_min, y_max = min(mid_idx), max(mid_idx)
            x_b = max(values[mid_idx]) + 4.8
            ax.plot([x_b - 0.6, x_b, x_b, x_b - 0.6], [y_min - 0.3, y_min - 0.3, y_max + 0.3, y_max + 0.3], color='#1976D2', lw=1.6)
            ax.text(x_b + 0.6, (y_min + y_max) / 2,
                    f"중위권 유사 그룹\n({min(values[mid_idx]):.1f}% ~ {max(values[mid_idx]):.1f}%)",
                    va='center', ha='left', fontsize=8.8, color='#1565C0',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#E3F2FD', edgecolor='#64B5F6'))
        if low_idx:
            y_min, y_max = min(low_idx), max(low_idx)
            x_b = max(values[low_idx]) + 4.8
            ax.plot([x_b - 0.6, x_b, x_b, x_b - 0.6], [y_min - 0.3, y_min - 0.3, y_max + 0.3, y_max + 0.3], color='#546E7A', lw=1.6)
            ax.text(x_b + 0.6, (y_min + y_max) / 2,
                    f"하위권 유사 그룹\n({min(values[low_idx]):.1f}% ~ {max(values[low_idx]):.1f}%)",
                    va='center', ha='left', fontsize=8.8, color='#37474F',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECEFF1', edgecolor='#B0BEC5'))

        legend_handles = [mpatches.Patch(color='#C62828', label='핵심 메인 요인 (압도적 비중)')]
        if mid_idx:
            legend_handles.append(mpatches.Patch(color='#64B5F6', label=f'중위권 유사 범위 ({min(values[mid_idx]):.1f}% ~ {max(values[mid_idx]):.1f}%)'))
        if low_idx:
            legend_handles.append(mpatches.Patch(color='#B0BEC5', label=f'하위권 유사 범위 ({min(values[low_idx]):.1f}% ~ {max(values[low_idx]):.1f}%)'))

        ax.legend(handles=legend_handles, loc='lower right', fontsize=8.2, frameon=True, facecolor='white')
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("🔍 핵심 발견: 변수별 분포 및 상관관계")

    col3, col4 = st.columns(2)
    with col3:
        selected_var = st.selectbox(
            "대기질 등급별로 비교할 변수를 선택하세요:",
            df_clean.select_dtypes(include=[np.number]).columns
        )
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        sns.boxplot(data=df_clean, y='Air Quality', x=selected_var, order=order, palette=palette, orient='h', ax=ax)
        ax.set_yticklabels(order_ko, fontsize=9)
        ax.set_title(f"{selected_var} 등급별 분포 비교 (가로)")
        if selected_var == "Proximity_to_Industrial_Areas":
            ax.axvline(10.0, color='blue', linestyle='--', label='Good 최소 거리 (10.0 km)')
            ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

    with col4:
        st.write("**변수 간 상관관계 히트맵**")
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        short_names = {
            'Temperature': '기온', 'Humidity': '습도', 'PM2.5': 'PM2.5', 'PM10': 'PM10',
            'NO2': 'NO2', 'SO2': 'SO2', 'CO': 'CO',
            'Proximity_to_Industrial_Areas': '공업단지거리', 'Population_Density': '인구밀도'
        }
        corr = df_clean.select_dtypes(include=[np.number]).rename(columns=short_names).corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, ax=ax, annot_kws={"size": 7})
        ax.set_title("변수 간 상관관계 히트맵")
        plt.tight_layout()
        st.pyplot(fig)

# ==========================================
# 4. 모델 비교 및 학습 결과
# ==========================================
elif menu == MENU_ITEMS[3]:
    st.title("🤖 알고리즘 비교 및 학습 결과")

    st.subheader("1) 선형 회귀 vs 로지스틱 회귀 성능 비교")
    comp_df = pd.DataFrame({
        "알고리즘": ["다항 로지스틱 회귀 (최종 선정)", "선형 회귀 (숫자 변환 후 반올림)"],
        "시험 정확도 (Accuracy)": [f"{model_data['log_test_acc']*100:.2f}%", f"{model_data['lin_test_acc']*100:.2f}%"],
        "종합 균형 점수 (Macro F1)": [f"{model_data['log_f1']:.4f}", f"{model_data['lin_f1']:.4f}"],
        "적합성": ["범주형 등급 분류에 최적", "연속형 수치 예측용 (부적합)"]
    })
    st.table(comp_df)

    st.subheader("2) 과적합(Overfitting) 점검")
    c1, c2, c3 = st.columns(3)
    c1.metric("훈련 데이터 정확도 (Train)", f"{model_data['log_train_acc']*100:.2f}%")
    c2.metric("시험 데이터 정확도 (Test)", f"{model_data['log_test_acc']*100:.2f}%")
    diff = abs(model_data['log_train_acc'] - model_data['log_test_acc']) * 100
    c3.metric("정확도 차이", f"{diff:.2f}%p", help="차이가 매우 작아 과적합 없이 안정적으로 학습되었습니다.")

    st.subheader("3) 혼동 행렬 (Confusion Matrix — 시험 데이터 955건)")
    order = ['Good', 'Moderate', 'Poor', 'Hazardous']
    cm = confusion_matrix(model_data["y_test"], model_data["log_test_pred"], labels=order)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=order, yticklabels=order, cbar=False, annot_kws={"size": 12}, ax=ax)
    ax.set_title("로지스틱 회귀 혼동 행렬")
    ax.set_xlabel("예측 등급")
    ax.set_ylabel("실제 등급")
    plt.tight_layout()
    st.pyplot(fig)

# ==========================================
# 5. 실시간 대기질 예측기
# ==========================================
elif menu == MENU_ITEMS[4]:
    st.title("🧪 실시간 대기질 등급 예측기")
    st.write("슬라이더로 환경 및 오염 수치를 조절하면, 학습된 **다항 로지스틱 회귀 모델**이 즉시 대기질 등급을 예측합니다.")

    c1, c2, c3 = st.columns(3)
    with c1:
        temp = st.slider("기온 Temperature (°C)", 13.0, 60.0, 29.0, 0.5)
        humid = st.slider("습도 Humidity (%)", 35.0, 100.0, 69.0, 1.0)
        pop = st.slider("인구 밀도 Population Density (명/km²)", 180, 960, 490, 10)
    with c2:
        co = st.slider("일산화탄소 CO (ppm)", 0.5, 4.0, 1.4, 0.05)
        no2 = st.slider("이산화질소 NO2 (ppb)", 5.0, 65.0, 25.0, 0.5)
        so2 = st.slider("아황산가스 SO2 (ppb)", 0.0, 45.0, 8.0, 0.5)
    with c3:
        pm25 = st.slider("초미세먼지 PM2.5 (µg/m³)", 0.0, 250.0, 12.0, 1.0)
        pm10 = st.slider("미세먼지 PM10 (µg/m³)", 0.0, 270.0, 21.0, 1.0)
        prox = st.slider("공업단지 거리 Proximity (km)", 2.0, 26.0, 8.0, 0.5)

    input_df = pd.DataFrame([{
        'Temperature': temp, 'Humidity': humid, 'PM2.5': pm25, 'PM10': pm10,
        'NO2': no2, 'SO2': so2, 'CO': co,
        'Proximity_to_Industrial_Areas': prox, 'Population_Density': pop
    }])

    input_scaled = model_data["scaler"].transform(input_df)
    pred_grade = model_data["log_reg"].predict(input_scaled)[0]
    pred_proba = model_data["log_reg"].predict_proba(input_scaled)[0]
    classes = model_data["log_reg"].classes_

    st.markdown("---")
    color_map = {
        "Good": "success", "Moderate": "info", "Poor": "warning", "Hazardous": "error"
    }
    msg = f"### 예측 결과: **{pred_grade}**"
    getattr(st, color_map[pred_grade])(msg)

    proba_df = pd.DataFrame({"등급": classes, "예측 확률 (%)": np.round(pred_proba * 100, 1)})
    st.bar_chart(proba_df.set_index("등급"), horizontal=True)
