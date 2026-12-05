
import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="Прогноз успеваемости",
    page_icon="📚",
    layout="centered"
)


@st.cache_resource
def load_model():
    return joblib.load("best_student_model_compressed.pkl")

try:
    model = load_model()
except Exception as e:
    st.error("Ошибка загрузки модели. Убедитесь, что файл best_student_model_compressed.pkl лежит рядом с app.py.")
    st.stop()

st.title("Прогноз успеваемости школьника")
st.write(
    "Заполните анкету, чтобы получить прогноз итогового "
    "экзаменационного балла."
)

st.subheader("Учебная деятельность")

hours_studied = st.number_input("Количество часов занятий", min_value=1, max_value=44, value=20)
attendance = st.slider("Посещаемость (%)", min_value=60, max_value=100, value=80)
tutoring_sessions = st.number_input("Количество дополнительных занятий", min_value=0, max_value=8, value=1)

st.subheader("Семья и школьная среда")

parental_involvement = st.selectbox("Участие родителей в обучении", ["Low", "Medium", "High"])
access_to_resources = st.selectbox("Доступ к учебным ресурсам", ["Low", "Medium", "High"])
extracurricular_activities = st.selectbox("Участие во внеурочной деятельности", ["No", "Yes"])
motivation_level = st.selectbox("Уровень мотивации", ["Low", "Medium", "High"])
internet_access = st.selectbox("Доступ к интернету", ["No", "Yes"])
family_income = st.selectbox("Доход семьи", ["Low", "Medium", "High"])
teacher_quality = st.selectbox("Качество преподавания", ["Low", "Medium", "High"])
school_type = st.selectbox("Тип школы", ["Public", "Private"])
peer_influence = st.selectbox("Влияние сверстников", ["Negative", "Neutral", "Positive"])
learning_disabilities = st.selectbox("Трудности в обучении", ["No", "Yes"])
parental_education_level = st.selectbox("Уровень образования родителей", ["High School", "College", "Postgraduate"])
distance_from_home = st.selectbox("Расстояние от дома до школы", ["Near", "Moderate", "Far"])
gender = st.selectbox("Пол", ["Female", "Male"])

st.subheader("Образ жизни")

sleep_hours = st.number_input("Количество часов сна", min_value=4, max_value=10, value=7)
physical_activity = st.number_input("Физическая активность", min_value=0, max_value=6, value=3)


if st.button("Предсказать результат", type="primary"):

    
    input_data = pd.DataFrame([{
        "Hours_Studied": hours_studied,
        "Attendance": attendance,
        "Parental_Involvement": parental_involvement,
        "Access_to_Resources": access_to_resources,
        "Extracurricular_Activities": extracurricular_activities,
        "Motivation_Level": motivation_level,
        "Internet_Access": internet_access,
        "Family_Income": family_income,
        "Teacher_Quality": teacher_quality,
        "School_Type": school_type,
        "Peer_Influence": peer_influence,
        "Physical_Activity": physical_activity,
        "Learning_Disabilities": learning_disabilities,
        "Parental_Education_Level": parental_education_level,
        "Distance_from_Home": distance_from_home,
        "Gender": gender,
        "Sleep_Hours": sleep_hours,
        "Tutoring_Sessions": tutoring_sessions
    }])

    try:
        prediction = model.predict(input_data)[0]
        prediction = max(0, min(100, prediction))

        st.success(f"Прогнозируемый результат: **{prediction:.1f}** балла из 100")

        if prediction < 50:
            grade = 2
        elif prediction < 70:
            grade = 3
        elif prediction < 85:
            grade = 4
        else:
            grade = 5
            

        st.info(f"Примерная оценка по пятибалльной шкале: **{grade}**")
        
        st.caption(
            "Перевод в пятибалльную шкалу является условным "
            "и не представляет собой официальную шкалу оценивания."
        )
    except Exception as e:
        st.error("Не удалось сделать прогноз. Ошибка формата данных.")
        st.write("Проверьте, совпадают ли названия колонок в коде с теми, на которых обучалась модель.")
