import streamlit as st
import time
import random
import pandas as pd
from huggingface_hub.utils.tqdm import progress_bar_states

st.title("하이퍼파라미터 튜닝 시뮬레이터")

# [Session State] 실험 기록 저장소 초기화
# 페이지가 새로고침 되어도 리스트가 사라지지 않고 유지됩니다
if 'history' not in st.session_state:
    st.session_state.history = []

# [Form] 입력 양식 (버튼 누르기 전까지 실행 방지)
with st.form("training_form"):
    st.subheader("모델 파라미터 설정")

    col1, col2, col3 = st.columns(3)
    with col1:
        learning_rate = st.slider("Learning Rate", 0.001, 0.1, 0.01)
    with col2:
        epochs = st.slider("Epochs", 1, 100, 10)
    with col3:
        batch_size = st.selectbox("Batch Size", (16,32,64,128))


    submitted = st.form_submit_button("학습 시작")
# 학습 로직 실행
if submitted:
    st.write(f"학습 시작 LR: {learning_rate}, EPOCHS: {epochs}, Batch_Size:{batch_size}" )

    # 진행률 표시 바
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i in range(100):
        time.sleep(0.01)
        progress_bar.progress(i + 1)
        status_text.text(f"Progress: {i+1}%")

    accuracy = random.uniform(0.70, 0.99)
    loss = random.uniform(0.1, 0.5)

    st.success(f"학습 완료! Accuracy: {accuracy:.4f}")

    # [Session State] 결과 저장
    # 이전 실험 결과들에 현재 결과를 추가함
    st.session_state.history.append({
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "loss": loss,
        "accuracy": accuracy
    })
# 저장된 실험 기록 출력
if len(st.session_state.history) > 0:
    st.markdown("---")
    st.subheader("실험 기록 Session State 유지")
    st.dataframe(pd.DataFrame(st.session_state.history))
    st.line_chart()

ines = st.button("기록 초기화")
if ines:
    st.session_state.history = []
    st.rerun()

