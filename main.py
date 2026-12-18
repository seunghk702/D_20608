with col2:
        st.subheader("대기질 결정 핵심 변수 중요도 (%)")
        import matplotlib.patches as mpatches
        import koreanize_matplotlib  # 한글 폰트 자동 적용

        # 영문 컬럼명 -> 한글 라벨 매핑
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

        # 수치 크기에 따라 색상 구분 (상위 2개 메인 / 중위권 / 하위권)
        colors = []
        for val in values:
            if val >= 25:
                colors.append("#C62828")   # 핵심 메인 요인 (빨강)
            elif val >= 6:
                colors.append("#64B5F6")   # 중위권 유사 그룹 (파랑)
            else:
                colors.append("#B0BEC5")   # 하위권 유사 그룹 (회색)

        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        y_pos = np.arange(len(labels_ko))
        bars = ax.barh(y_pos, values, color=colors, height=0.65, zorder=3)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_ko, fontsize=10)
        ax.set_xlim(0, max(values) + 12)
        ax.xaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ax.set_xlabel("중요도 (%)", fontsize=10)
        ax.set_title("변수별 대기질 등급 결정 중요도 (%)", fontsize=13, fontweight='bold', pad=12)

        # 막대 끝 수치 및 1·2위 메인 요인 표시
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

        # 유사 그룹 범위(중위권 / 하위권) 자동 계산 및 범례 표시
        mid_vals = [v for v in values if 6 <= v < 25]
        low_vals = [v for v in values if v < 6]
        legend_handles = [
            mpatches.Patch(color='#C62828', label='핵심 메인 요인 (압도적 비중)')
        ]
        if mid_vals:
            legend_handles.append(
                mpatches.Patch(color='#64B5F6', label=f'중위권 유사 범위 ({min(mid_vals):.1f}% ~ {max(mid_vals):.1f}%)')
            )
        if low_vals:
            legend_handles.append(
                mpatches.Patch(color='#B0BEC5', label=f'하위권 유사 범위 ({min(low_vals):.1f}% ~ {max(low_vals):.1f}%)')
            )

        ax.legend(handles=legend_handles, loc='lower right', fontsize=8.5, frameon=True, facecolor='white')
        plt.tight_layout()
        st.pyplot(fig)
