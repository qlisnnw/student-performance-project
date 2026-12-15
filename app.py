
import streamlit as st
import pandas as pd
import joblib
import os
import shap


st.set_page_config(
    page_title="Прогноз успеваемости",
    page_icon="📚",
    layout="centered"
)


@st.cache_resource
def load_model():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "best_student_model_compressed.pkl")
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error("Ошибка загрузки модели. Убедитесь, что файл модели лежит рядом с app.py.")
    st.stop()

st.title("Прогноз успеваемости школьника")
st.write("Заполните анкету, чтобы получить прогноз итогового экзаменационного балла.")

st.subheader("Учебная деятельность")

hours_studied = st.number_input("Количество часов занятий", min_value=1, max_value=44, value=20)
attendance = st.slider("Посещаемость (%)", min_value=60, max_value=100, value=80)
tutoring_sessions = st.number_input("Количество дополнительных занятий", min_value=0, max_value=8, value=1)

st.subheader("Семья и школьная среда")



dict_level = {"Низкий": "Low", "Средний": "Medium", "Высокий": "High"}
dict_yes_no = {"Нет": "No", "Да": "Yes"}
dict_school_type = {"Государственная": "Public", "Частная": "Private"}
dict_peer = {"Негативное": "Negative", "Нейтральное": "Neutral", "Позитивное": "Positive"}
dict_edu = {"Школа": "High School", "Колледж": "College", "Магистратура/Аспирантура": "Postgraduate"}
dict_dist = {"Близко": "Near", "Средне": "Moderate", "Далеко": "Far"}
dict_gender = {"Женский": "Female", "Мужской": "Male"}


parental_involvement = dict_level[st.selectbox(
    "Участие родителей в обучении",
    list(dict_level.keys()),
    help="""
    Низкий — родители редко интересуются учёбой ученика.

    Средний — родители периодически проверяют успеваемость
    и помогают при необходимости.

    Высокий — родители регулярно интересуются учёбой,
    поддерживают ученика и помогают организовать занятия.
    """
)]
access_to_resources = dict_level[st.selectbox(
    "Доступ к учебным ресурсам",
    list(dict_level.keys()),
    help="""
    Низкий — ограниченный доступ к учебникам,
    компьютеру, интернету и другим учебным материалам.

    Средний — есть доступ к основным учебным материалам,
    но не ко всем дополнительным ресурсам.

    Высокий — широкий доступ к учебникам, компьютеру,
    интернету и дополнительным материалам.
    """
)]
extracurricular_activities = dict_yes_no[st.selectbox(
    "Участие во внеурочной деятельности",
    list(dict_yes_no.keys()),
    help="""
    Нет — ученик не участвует во внеклассных мероприятиях.

    Да — ученик посещает кружки, спортивные секции,
    клубы или участвует в других мероприятиях.
    """
)]

motivation_level = dict_level[st.selectbox(
    "Уровень мотивации",
    list(dict_level.keys()),
    help="""
    Низкий — ученик проявляет небольшой интерес к учёбе
    и не всегда стремится выполнять учебные задачи.

    Средний — ученик проявляет умеренный интерес
    и старается выполнять основные учебные задачи.

    Высокий — ученик заинтересован в обучении,
    проявляет инициативу и стремится достигать целей.
    """
)]

internet_access = dict_yes_no[st.selectbox(
    "Доступ к интернету",
    list(dict_yes_no.keys()),
    help="""
    Нет — у ученика отсутствует доступ к интернету.

    Да — у ученика есть доступ к интернету,
    который можно использовать для обучения.
    """
)]

family_income = dict_level[st.selectbox(
    "Доход семьи",
    list(dict_level.keys()),
    help="""
    Низкий — низкий уровень дохода семьи.

    Средний — средний уровень дохода семьи.

    Высокий — высокий уровень дохода семьи.
    """
)]

teacher_quality = dict_level[st.selectbox(
    "Качество преподавания",
    list(dict_level.keys()),
    help="""
    Низкое — низкая оценка качества преподавания.

    Среднее — средняя оценка качества преподавания.

    Высокое — высокая оценка качества преподавания.
    """
)]

school_type = dict_school_type[st.selectbox(
    "Тип школы",
    list(dict_school_type.keys()),
    help="""
    Государственная — школа относится к государственной системе образования.

    Частная — школа является частным образовательным учреждением.
    """
)]

peer_influence = dict_peer[st.selectbox(
    "Влияние сверстников",
    list(dict_peer.keys()),
    help="""
    Отрицательное — окружение оказывает преимущественно
    отрицательное влияние на отношение ученика к учёбе.

    Нейтральное — окружение не оказывает выраженного
    положительного или отрицательного влияния.

    Положительное — окружение оказывает преимущественно
    положительное влияние на отношение к учёбе.
    """
)]

learning_disabilities = dict_yes_no[st.selectbox(
    "Трудности в обучении",
    list(dict_yes_no.keys()),
    help="""
    Нет — у ученика нет отмеченных трудностей,
    связанных с процессом обучения.

    Да — у ученика есть особенности, которые могут
    затруднять усвоение учебного материала
    и выполнение заданий.
    """
)]


parental_education_level = dict_edu[st.selectbox(
    "Уровень образования родителей",
    list(dict_edu.keys()),
    help="""
    Средняя школа — родители имеют среднее образование.

    Колледж — родители имеют образование колледжного уровня.

    Послевузовское — родители имеют образование
    выше уровня бакалавриата.
    """
)]
distance_from_home = dict_dist[st.selectbox("Расстояние от дома до школы", list(dict_dist.keys()))]
gender = dict_gender[st.selectbox("Пол", list(dict_gender.keys()))]

st.subheader("Образ жизни")

sleep_hours = st.number_input("Количество часов сна", min_value=4, max_value=10, value=7)
physical_activity = st.number_input("Физическая активность (часов в неделю)", min_value=0, max_value=6, value=3)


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

        st.success(
        f"Прогнозируемый результат: **{prediction:.1f}** балла из 100"
        )

        if prediction < 50:
            grade = 2
        elif prediction < 70:
            grade = 3
        elif prediction < 85:
            grade = 4
        else:
            grade = 5

        st.info(
            f"Примерная оценка по пятибалльной шкале: **{grade}**"
        )

        st.caption(
            "Перевод в пятибалльную шкалу является условным "
            "и не представляет собой официальную шкалу оценивания."
        )

    
        st.subheader("Почему получился такой результат?")

        try:
            transformed_input = model.named_steps["preprocessor"].transform(
                input_data
            )

            if hasattr(transformed_input, "toarray"):
                transformed_input = transformed_input.toarray()

            feature_names = (
                model.named_steps["preprocessor"].get_feature_names_out()
            )

            explainer = shap.TreeExplainer(
                model.named_steps["regressor"]
            )

            shap_values = explainer(transformed_input)
            contributions = shap_values.values[0]

            feature_names_ru = {
    "Attendance": "Посещаемость",
    "Hours_Studied": "Время подготовки",
    "Tutoring_Sessions": "Дополнительные занятия",
    "Sleep_Hours": "Продолжительность сна",
    "Physical_Activity": "Физическая активность",
    "Parental_Involvement": "Участие родителей",
    "Access_to_Resources": "Доступ к учебным ресурсам",
    "Extracurricular_Activities": "Внеучебная деятельность",
    "Motivation_Level": "Уровень мотивации",
    "Internet_Access": "Доступ к интернету",
    "Family_Income": "Доход семьи",
    "Teacher_Quality": "Качество преподавания",
    "School_Type": "Тип школы",
    "Peer_Influence": "Влияние окружения",
    "Learning_Disabilities": "Трудности в обучении",
    "Parental_Education_Level": "Уровень образования родителей",
    "Distance_from_Home": "Расстояние от дома",
    "Gender": "Пол",
    "Sleep_Hours": "Продолжительность сна",
    "Tutoring_Sessions": "Дополнительные занятия"
}
            
            explanation_df = pd.DataFrame({
                "Характеристика": feature_names,
                "Вклад": contributions
            })

            explanation_df["Абсолютный вклад"] = (
                explanation_df["Вклад"].abs()
            )

            explanation_df = explanation_df.sort_values(
                by="Абсолютный вклад",
                ascending=False
            ).head(5)

            explanation_df["Вклад"] = explanation_df["Вклад"].round(2)

            explanation_df["Объяснение"] = explanation_df["Вклад"].apply(
                lambda x: "Повысила прогноз" if x > 0
                else "Понизила прогноз" if x < 0
                else "Практически не изменила прогноз"
            )
            explanation_df["Характеристика"] = (
                explanation_df["Характеристика"]
                .str.replace("num__", "", regex=False)
                .str.replace("cat__", "", regex=False)
            )

            explanation_df["Характеристика"] = (
                explanation_df["Характеристика"].apply(
                    lambda x: next(
                        (
                           ru + " (" + x[len(en) + 1:] + ")"
                           for en, ru in feature_names_ru.items()
                           if x.startswith(en + "_")
                        ),
                        feature_names_ru.get(x, x)
                    )
                 )
              )
            st.dataframe(
                explanation_df[
                    ["Характеристика", "Вклад", "Объяснение"]
                ],
                hide_index=True,
                use_container_width=True
            )
            positive = explanation_df[
                explanation_df["Вклад"] > 0
            ]

            negative = explanation_df[
                 explanation_df["Вклад"] < 0
            ]

            positive_sum = positive["Вклад"].sum()
            negative_sum = abs(negative["Вклад"].sum())

            st.subheader("Что означает результат?")

            if positive_sum > negative_sum:
                st.write(
                    "В этом прогнозе положительный вклад характеристик "
                    "оказался сильнее отрицательного. Поэтому они "
                    "в большей степени повысили предполагаемый балл."
                )
            elif negative_sum > positive_sum:
                st.write(
                    "В этом прогнозе отрицательный вклад характеристик "
                    "оказался сильнее положительного. Поэтому они "
                    "в большей степени снизили предполагаемый балл."
                )
            else:
                st.write(
                    "Положительный и отрицательный вклад характеристик "
                    "оказались примерно одинаковыми."
                )

            st.caption(
                "Прогноз не является гарантией результата. "
                "Он основан на закономерностях, найденных в обучающих данных."
            )

        except Exception as shap_error:
            st.warning("Не удалось построить объяснение прогноза.")
            st.caption(str(shap_error))

    except Exception as e:
        st.error("Не удалось сделать прогноз. Ошибка формата данных.")
        st.exception(e)

      
