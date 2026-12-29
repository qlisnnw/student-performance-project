
import streamlit as st
import pandas as pd
import joblib
import os
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Анализ успеваемости школьников",
    page_icon="📚",
    layout="wide"
)

@st.cache_resource
def load_model():
    folder = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(folder, "best_student_model_hist.pkl")
    return joblib.load(path)

@st.cache_data
def load_background():
    folder = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(folder, "shap_background.csv")
    return pd.read_csv(path)

try:
    model = load_model()
    background = load_background()
except Exception as e:
    st.error("Не удалось загрузить модель или файл shap_background.csv.")
    st.exception(e)
    st.stop()

st.title("Анализ успеваемости школьников")
st.write(
    "Проект посвящён исследованию факторов, связанных "
    "с учебными результатами, с использованием анализа данных "
    "и методов машинного обучения."
)

tab1, tab2, tab3 = st.tabs([
    "🎓 Прогноз успеваемости",
    "📊 Анализ модели",
    "🌍 Исследование PISA 2025"
])

with tab1:
    st.header("Прогноз экзаменационного балла")
    st.write(
        "Заполните анкету, чтобы получить индивидуальный "
        "прогноз экзаменационного результата."
    )

    st.subheader("Учебная деятельность")

    hours_studied = st.number_input(
        "Количество часов занятий",
        min_value=1, max_value=44, value=20
    )
    attendance = st.slider(
        "Посещаемость (%)",
        min_value=60, max_value=100, value=80
    )
    tutoring_sessions = st.number_input(
        "Количество дополнительных занятий",
        min_value=0, max_value=8, value=1
    )

    st.subheader("Семья и школьная среда")

    dict_level = {
        "Низкий": "Low",
        "Средний": "Medium",
        "Высокий": "High"
    }
    dict_yes_no = {"Нет": "No", "Да": "Yes"}
    dict_school_type = {
        "Государственная": "Public",
        "Частная": "Private"
    }
    dict_peer = {
        "Негативное": "Negative",
        "Нейтральное": "Neutral",
        "Позитивное": "Positive"
    }
    dict_edu = {
        "Школа": "High School",
        "Колледж": "College",
        "Магистратура/Аспирантура": "Postgraduate"
    }
    dict_dist = {
        "Близко": "Near",
        "Средне": "Moderate",
        "Далеко": "Far"
    }
    dict_gender = {
        "Женский": "Female",
        "Мужской": "Male"
    }

    parental_involvement = dict_level[
        st.selectbox("Участие родителей в обучении", list(dict_level.keys()))
    ]
    access_to_resources = dict_level[
        st.selectbox("Доступ к учебным ресурсам", list(dict_level.keys()))
    ]
    extracurricular_activities = dict_yes_no[
        st.selectbox("Участие во внеурочной деятельности", list(dict_yes_no.keys()))
    ]
    motivation_level = dict_level[
        st.selectbox("Уровень мотивации", list(dict_level.keys()))
    ]
    internet_access = dict_yes_no[
        st.selectbox("Доступ к интернету", list(dict_yes_no.keys()))
    ]
    family_income = dict_level[
        st.selectbox("Доход семьи", list(dict_level.keys()))
    ]
    teacher_quality = dict_level[
        st.selectbox("Качество преподавания", list(dict_level.keys()))
    ]
    school_type = dict_school_type[
        st.selectbox("Тип школы", list(dict_school_type.keys()))
    ]
    peer_influence = dict_peer[
        st.selectbox("Влияние сверстников", list(dict_peer.keys()))
    ]
    learning_disabilities = dict_yes_no[
        st.selectbox("Трудности в обучении", list(dict_yes_no.keys()))
    ]
    parental_education_level = dict_edu[
        st.selectbox("Уровень образования родителей", list(dict_edu.keys()))
    ]
    distance_from_home = dict_dist[
        st.selectbox("Расстояние от дома до школы", list(dict_dist.keys()))
    ]
    gender = dict_gender[
        st.selectbox("Пол", list(dict_gender.keys()))
    ]

    st.subheader("Образ жизни")

    sleep_hours = st.number_input(
        "Количество часов сна",
        min_value=4, max_value=10, value=7
    )
    physical_activity = st.number_input(
        "Физическая активность (часов в неделю)",
        min_value=0, max_value=6, value=3
    )

    if st.button("Предсказать результат", type="primary"):
        input_data = pd.DataFrame([{
            "Hours_Studied": hours_studied,
            "Attendance": attendance,
            "Parental_Involvement": parental_involvement,
            "Access_to_Resources": access_to_resources,
            "Extracurricular_Activities": extracurricular_activities,
            "Sleep_Hours": sleep_hours,
            "Motivation_Level": motivation_level,
            "Internet_Access": internet_access,
            "Tutoring_Sessions": tutoring_sessions,
            "Family_Income": family_income,
            "Teacher_Quality": teacher_quality,
            "School_Type": school_type,
            "Peer_Influence": peer_influence,
            "Physical_Activity": physical_activity,
            "Learning_Disabilities": learning_disabilities,
            "Parental_Education_Level": parental_education_level,
            "Distance_from_Home": distance_from_home,
            "Gender": gender
        }])

        try:
            prediction = float(model.predict(input_data)[0])

            if prediction < 50:
                grade = 2
                grade_text = "Неудовлетворительно"
            elif prediction < 70:
                grade = 3
                grade_text = "Удовлетворительно"
            elif prediction < 85:
                grade = 4
                grade_text = "Хорошо"
            else:
                grade = 5
                grade_text = "Отлично"

            st.divider()
            st.header("Результат прогнозирования")

            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "Прогнозируемый экзаменационный балл",
                    f"{prediction:.1f} / 100"
                )
            with col2:
                st.metric(
                    "Оценка по пятибалльной шкале",
                    f"{grade} — {grade_text}"
                )

            st.subheader("Положение результата на шкале")
            display_score = min(max(prediction, 0), 100)
            st.progress(display_score / 100)

            scale_cols = st.columns(4)
            scale_info = [
                ("2", "0–49", "Неудовлетворительно"),
                ("3", "50–69", "Удовлетворительно"),
                ("4", "70–84", "Хорошо"),
                ("5", "85–100", "Отлично")
            ]

            for col, (number, interval, description) in zip(
                scale_cols, scale_info
            ):
                with col:
                    st.markdown(f"### {number}")
                    st.caption(f"{interval} баллов")
                    st.caption(description)

            st.caption(
                "Перевод в пятибалльную шкалу является условным "
                "и используется в рамках данного проекта."
            )

            st.divider()
            st.header("Почему модель выдала такой результат?")
            st.write(
                "График показывает, как отдельные характеристики "
                "анкеты связаны с отклонением прогноза от базового "
                "значения модели."
            )

            feature_names = list(model.feature_names_in_)
            background_data = background[feature_names]

            def predict_function(data):
                if isinstance(data, pd.DataFrame):
                    prepared = data[feature_names]
                else:
                    prepared = pd.DataFrame(
                        data,
                        columns=feature_names
                    )
                return model.predict(prepared)

            explainer = shap.Explainer(
                predict_function,
                background_data,
                algorithm="permutation"
            )

            shap_values = explainer(
                input_data,
                max_evals=181
            )

            values = shap_values.values[0]

            shap_names = {
                "Hours_Studied": "Время подготовки",
                "Attendance": "Посещаемость",
                "Parental_Involvement": "Участие родителей",
                "Access_to_Resources": "Доступ к ресурсам",
                "Extracurricular_Activities": "Внеурочная деятельность",
                "Sleep_Hours": "Продолжительность сна",
                "Motivation_Level": "Мотивация",
                "Internet_Access": "Доступ к интернету",
                "Tutoring_Sessions": "Дополнительные занятия",
                "Family_Income": "Доход семьи",
                "Teacher_Quality": "Качество преподавания",
                "School_Type": "Тип школы",
                "Peer_Influence": "Влияние сверстников",
                "Physical_Activity": "Физическая активность",
                "Learning_Disabilities": "Трудности в обучении",
                "Parental_Education_Level": "Образование родителей",
                "Distance_from_Home": "Расстояние до школы",
                "Gender": "Пол"
            }

            shap_df = pd.DataFrame({
                "Признак": [
                    shap_names.get(name, name)
                    for name in feature_names
                ],
                "Вклад": values
            })

            shap_df["Модуль вклада"] = shap_df["Вклад"].abs()
            shap_df = shap_df.sort_values(
                "Модуль вклада",
                ascending=True
            ).tail(10)

            st.subheader("Индивидуальный вклад характеристик")

            fig, ax = plt.subplots(figsize=(10, 6))
            colors = [
                "#2E9D68" if value > 0 else "#D65B5B"
                for value in shap_df["Вклад"]
            ]

            ax.barh(
                shap_df["Признак"],
                shap_df["Вклад"],
                color=colors
            )
            ax.axvline(0, color="gray", linewidth=1)
            ax.set_xlabel(
                "Вклад в прогнозируемый результат (баллы)"
            )
            ax.set_title(
                "Вклад характеристик в индивидуальный прогноз"
            )

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            positive = shap_df[
                shap_df["Вклад"] > 0
            ].sort_values("Вклад", ascending=False)

            negative = shap_df[
                shap_df["Вклад"] < 0
            ].sort_values("Вклад")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 🟢 Положительный вклад")
                if len(positive) > 0:
                    for _, row in positive.iterrows():
                        st.write(
                            f"**{row['Признак']}**: "
                            f"+{row['Вклад']:.2f}"
                        )
                else:
                    st.write("В этом списке таких признаков нет.")

            with col2:
                st.markdown("#### 🔴 Отрицательный вклад")
                if len(negative) > 0:
                    for _, row in negative.iterrows():
                        st.write(
                            f"**{row['Признак']}**: "
                            f"{row['Вклад']:.2f}"
                        )
                else:
                    st.write("В этом списке таких признаков нет.")

            st.info(
                "Положительный вклад означает, что признак "
                "повышает прогноз относительно базового значения "
                "модели. Отрицательный — снижает его. "
                "Это объяснение работы модели, а не доказательство "
                "причинного влияния характеристики на успеваемость."
            )

            st.subheader("Введённые характеристики")
            st.dataframe(
                input_data,
                hide_index=True,
                use_container_width=True
            )

            st.warning(
                "Прогноз является оценкой модели, а не гарантией "
                "фактического экзаменационного результата. "
                "В исходном датасете мало наблюдений с очень высокими "
                "результатами и нет оценок ниже 55 баллов."
            )

        except Exception as e:
            st.error("Не удалось выполнить прогноз или построить объяснение.")
            st.exception(e)

with tab2:
    st.header("Оценка качества модели")
    st.write(
        "Для прогнозирования используется алгоритм "
        "HistGradientBoostingRegressor."
    )

    st.subheader("Результаты на тестовой выборке")

    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", "0.941")
    col2.metric("RMSE", "2.030")
    col3.metric("R²", "0.708")

    st.write("""
    **Интерпретация показателей:**
    - MAE — средняя абсолютная ошибка прогноза.
    - RMSE — показатель ошибки, сильнее учитывающий крупные отклонения.
    - R² — доля вариации целевого показателя, объясняемая моделью
      на тестовой выборке.
    """)

    st.subheader("Сравнение алгоритмов")

    comparison = pd.DataFrame({
        "Модель": [
            "Random Forest",
            "Extra Trees",
            "Gradient Boosting",
            "HistGradientBoosting"
        ],
        "MAE": [1.161, 1.121, 0.971, 0.941],
        "RMSE": [2.144, 2.106, 2.050, 2.030],
        "R²": [0.675, 0.686, 0.703, 0.708]
    })

    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.bar_chart(
        comparison.set_index("Модель")[["MAE"]]
    )

    st.subheader("Важность признаков")

    importance = pd.DataFrame({
        "Признак": [
            "Посещаемость",
            "Время подготовки",
            "Доступ к учебным ресурсам",
            "Участие родителей",
            "Дополнительные занятия",
            "Доход семьи",
            "Влияние сверстников",
            "Мотивация",
            "Образование родителей",
            "Расстояние от дома",
            "Качество преподавания",
            "Доступ к интернету",
            "Внеурочная деятельность",
            "Трудности в обучении",
            "Физическая активность",
            "Пол",
            "Тип школы",
            "Продолжительность сна"
        ],
        "Важность": [
            1.8982, 1.3414, 0.3078, 0.2647, 0.2202,
            0.0947, 0.0863, 0.0756, 0.0718, 0.0639,
            0.0479, 0.0361, 0.0351, 0.0307, 0.0222,
            0.0015, -0.0003, -0.0021
        ]
    })

    importance = importance.sort_values("Важность", ascending=False)

    st.bar_chart(
        importance.set_index("Признак")
    )

    st.caption(
        "Важность рассчитана методом permutation importance. "
        "Она отражает изменение качества модели при перемешивании "
        "значений признака, а не причинное влияние на успеваемость. "
        "Отрицательные значения означают, что перемешивание "
        "признака немного улучшило результат."
    )

    st.subheader("Ограничения исследования")

    st.write("""
    - Данные содержат мало наблюдений с очень высокими результатами.
    - В исходном датасете нет оценок ниже 55 баллов.
    - Поэтому качество прогнозирования на крайних участках шкалы ограничено.
    - Выявленные связи не доказывают причинно-следственные отношения.
    """)

with tab3:
    st.header("Международное исследование PISA 2025")

    st.write("""
    В этом разделе рассматриваются результаты математической
    грамотности участников PISA 2025 и их связь с отдельными
    характеристиками учебной деятельности.

    PISA использует собственную шкалу результатов. Эти показатели
    нельзя напрямую сравнивать с экзаменационными баллами
    первого датасета.
    """)

    st.subheader("Участники с наиболее высокими результатами")

    top_countries = pd.DataFrame({
        "Участник PISA": [
            "B-S-J-Z (Китай)",
            "Сингапур",
            "Макао (Китай)",
            "Китайский Тайбэй",
            "Япония",
            "Корея",
            "Гонконг (Китай)",
            "Эстония",
            "Швейцария",
            "Великобритания"
        ],
        "Средний результат": [
            612.43, 562.90, 549.30, 546.19, 525.38,
            522.30, 521.71, 507.90, 499.15, 487.57
        ]
    })

    st.bar_chart(
        top_countries.set_index("Участник PISA")
    )

    st.dataframe(top_countries, hide_index=True, use_container_width=True)

    st.caption(
        "Предварительные взвешенные средние по рассчитанным данным. "
        "Это не официальный рейтинг PISA."
    )

    st.subheader("Связь учебных характеристик с математическими результатами")

    factor_choice = st.selectbox(
        "Выберите характеристику",
        [
            "Пропуски занятий",
            "Интерес семьи к обучению",
            "Интерес к изучению нового",
            "Планирование учёбы",
            "Время выполнения домашних заданий",
            "Пол"
        ]
    )

    pisa_data = {
        "Пропуски занятий": {
            "Категория": [
                "Никогда",
                "1–2 раза",
                "3–4 раза",
                "5 и более раз"
            ],
            "Средний результат": [
                435.94, 397.24, 390.88, 389.84
            ]
        },
        "Интерес семьи к обучению": {
            "Категория": [
                "Почти никогда",
                "1–2 раза в год",
                "1–2 раза в месяц",
                "1–2 раза в неделю",
                "Каждый день"
            ],
            "Средний результат": [
                411.59, 394.65, 429.74, 452.63, 433.38
            ]
        },
        "Интерес к изучению нового": {
            "Категория": [
                "Полностью не согласен",
                "Не согласен",
                "Нейтрально",
                "Согласен",
                "Полностью согласен"
            ],
            "Средний результат": [
                357.43, 382.09, 438.98, 429.83, 431.12
            ]
        },
        "Планирование учёбы": {
            "Категория": [
                "Почти никогда",
                "Иногда",
                "Часто",
                "Очень часто"
            ],
            "Средний результат": [
                444.88, 432.25, 429.09, 426.54
            ]
        },
        "Время выполнения домашних заданий": {
            "Категория": [
                "До 30 минут",
                "30 минут – 1 час",
                "1–2 часа",
                "2–3 часа",
                "3–4 часа",
                "Более 4 часов"
            ],
            "Средний результат": [
                415.36, 424.43, 440.28,
                445.91, 444.02, 412.29
            ]
        },
        "Пол": {
            "Категория": [
                "Девушки",
                "Юноши"
            ],
            "Средний результат": [
                416.22, 427.52
            ]
        }
    }

    selected_data = pd.DataFrame(pisa_data[factor_choice])

    st.bar_chart(
        selected_data.set_index("Категория")
    )

    st.dataframe(
        selected_data,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Средние результаты рассчитаны с использованием весов "
        "PISA и 10 plausible values. Показаны групповые различия, "
        "а не причинное влияние характеристик на результаты."
    )

    st.subheader("Методологические особенности PISA")

    st.write("""
    - Используются результаты математической грамотности PV1–PV10.
    - При расчётах применяются веса учащихся.
    - PISA оценивает математическую грамотность, а не школьные оценки.
    - Участники PISA включают страны, территории и отдельные экономики.
    - Результаты двух датасетов анализируются раздельно.
    """)

st.divider()
st.caption(
    "Учебный исследовательский проект. "
    "Результаты моделей и статистические связи имеют ограничения."
)
