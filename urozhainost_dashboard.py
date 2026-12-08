from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from scipy.stats import kurtosis, shapiro
from statsmodels.api import OLS
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    het_breuschpagan,
)
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from trend_urozhainosti import (
    MIN_TRAINING_LENGTH,
    MIN_VALIDATION_YEARS,
    fit_model,
    load_yield_data,
    make_design_matrix,
    predict,
    score_periods,
    select_period,
)


DATA_FILE = Path(__file__).with_name("урожайность.xlsx")

st.set_page_config(
    page_title="Анализ урожайности зерновых",
    page_icon=":material/monitoring:",
    layout="wide",
)

st.html(
    '<style>#MainMenu, .stDeployButton, .stAppDeployButton {visibility: hidden;}</style>',
    width="content",
)


@st.cache_data(show_spinner=False)
def read_uploaded_data(file_bytes):
    return load_yield_data(BytesIO(file_bytes))


def calculate_metrics(actual, predicted):
    errors = actual - predicted
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    return rmse, mae


def calculate_r_squared(actual, fitted):
    total = float(np.sum((actual - np.mean(actual)) ** 2))
    if total == 0:
        return float("nan")
    residual = float(np.sum((actual - fitted) ** 2))
    return 1 - residual / total


def format_number(value, digits=3):
    formatted = f"{float(value):.{digits}f}".rstrip("0").rstrip(".")
    return formatted.replace(".", ",")


def format_p_value(value):
    probability = float(value)
    if probability < 0.0001:
        return "< 0,0001"
    return format_number(probability, 6)


def bg_auxiliary_design_is_estimable(residuals, design, order):
    lagged_residuals = np.column_stack(
        [
            np.concatenate((np.zeros(lag), residuals[:-lag]))
            for lag in range(1, order + 1)
        ]
    )
    auxiliary_design = np.column_stack((design, lagged_residuals))
    return (
        len(residuals) > auxiliary_design.shape[1]
        and np.linalg.matrix_rank(auxiliary_design)
        == auxiliary_design.shape[1]
    )


def calculate_statistical_diagnostics(
    years, yields, period, future_years, selected_model
):
    t = years - years[0] + 1
    model_specs = [
        ("Линейная", None, ["β₀ — константа", "β₁ — время"]),
        (
            "Тригонометрическая",
            period,
            [
                "β₀ — константа",
                "β₁ — время",
                "β₂ — синус",
                "β₃ — косинус",
            ],
        ),
    ]
    summary_rows = []
    coefficient_rows = []
    autocorrelation_rows = []
    autocorrelation_metrics = {}
    normality_rows = []
    shape_rows = []
    variance_rows = []
    fitted_models = {}
    alpha = 0.05

    for model_name, model_period, coefficient_names in model_specs:
        design = make_design_matrix(t, model_period)
        fitted_model = OLS(yields, design).fit()
        fitted_models[model_name] = fitted_model
        f_p_value = float(fitted_model.f_pvalue)
        summary_rows.append(
            {
                "Модель": model_name,
                "R²": format_number(fitted_model.rsquared, 4),
                "R²_adj": format_number(fitted_model.rsquared_adj, 4),
                "F": format_number(fitted_model.fvalue, 4),
                "df F": (
                    f"{int(round(fitted_model.df_model))}, "
                    f"{int(round(fitted_model.df_resid))}"
                ),
                "p-value": format_p_value(f_p_value),
                "Результат": (
                    "Значимо"
                    if f_p_value < alpha
                    else "Не значимо"
                ),
            }
        )

        for name, estimate, standard_error, t_value, p_value in zip(
            coefficient_names,
            fitted_model.params,
            fitted_model.bse,
            fitted_model.tvalues,
            fitted_model.pvalues,
        ):
            coefficient_rows.append(
                {
                    "Модель": model_name,
                    "Коэффициент": name,
                    "Оценка": format_number(estimate, 4),
                    "SE": format_number(standard_error, 4),
                    "t": format_number(t_value, 4),
                    "p-value": format_p_value(p_value),
                    "Результат": (
                        "Значим"
                        if p_value < alpha
                        else "Не значим"
                    ),
                }
            )

        residuals = fitted_model.resid
        durbin_watson_value = float(durbin_watson(residuals))
        bg_p_values = {}
        for order in (1, 2):
            if bg_auxiliary_design_is_estimable(residuals, design, order):
                bg_lm, bg_p_value, _, _ = acorr_breusch_godfrey(
                    fitted_model,
                    nlags=order,
                    result_object=False,
                )
                bg_p_values[order] = float(bg_p_value)
                result_label = (
                    "Выявлена"
                    if bg_p_value < alpha
                    else "Не выявлена"
                )
                lm_value = format_number(bg_lm, 4)
                p_value = format_p_value(bg_p_value)
            else:
                bg_p_values[order] = None
                result_label = "Не оценён"
                lm_value = "—"
                p_value = "—"
            autocorrelation_rows.append(
                {
                    "Модель": model_name,
                    "Порядок BG": order,
                    "DW": format_number(durbin_watson_value, 4),
                    "LM": lm_value,
                    "p-value": p_value,
                    "Результат": result_label,
                }
            )
        autocorrelation_metrics[model_name] = {
            "DW": durbin_watson_value,
            "BG1 p-value": bg_p_values[1],
            "BG2 p-value": bg_p_values[2],
        }

        shapiro_statistic, shapiro_p_value = shapiro(residuals)
        jb_statistic, jb_p_value, skewness, _ = jarque_bera(residuals)
        excess_kurtosis = float(kurtosis(residuals, fisher=True, bias=False))
        normality_passed = (
            shapiro_p_value >= alpha and jb_p_value >= alpha
        )
        normality_rows.append(
            {
                "Модель": model_name,
                "Шапиро—Уилк W": format_number(shapiro_statistic, 4),
                "p-value Шапиро": format_p_value(shapiro_p_value),
                "Харке—Бера JB": format_number(jb_statistic, 4),
                "p-value JB": format_p_value(jb_p_value),
                "Результат": (
                    "Не отвергнута"
                    if normality_passed
                    else "Отвергнута"
                ),
            }
        )
        shape_rows.append(
            {
                "Модель": model_name,
                "Асимметрия остатков": format_number(skewness, 4),
                "Эксцесс остатков": format_number(excess_kurtosis, 4),
            }
        )

        bp_lm, bp_p_value, _, _ = het_breuschpagan(
            residuals, design, robust=True
        )
        variance_rows.append(
            {
                "Модель": model_name,
                "LM Бройша—Пагана": format_number(bp_lm, 4),
                "p-value": format_p_value(bp_p_value),
                "Результат": (
                    "Не выявлена"
                    if bp_p_value >= alpha
                    else "Выявлена"
                ),
            }
        )

    harmonic_model = fitted_models["Тригонометрическая"]
    harmonic_test = harmonic_model.f_test(
        np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    )
    harmonic_f = float(np.asarray(harmonic_test.fvalue).squeeze())
    harmonic_p = float(np.asarray(harmonic_test.pvalue).squeeze())
    summary_rows.append(
        {
            "Модель": "Гармоники совместно",
            "R²": "—",
            "R²_adj": "—",
            "F": format_number(harmonic_f, 4),
            "df F": (
                f"2, {int(round(harmonic_model.df_resid))}"
            ),
            "p-value": format_p_value(harmonic_p),
            "Результат": (
                "Значимы"
                if harmonic_p < alpha
                else "Не значимы"
            ),
        }
    )

    selected_period = period if selected_model == "Тригонометрическая" else None
    selected_fit = fitted_models[selected_model]
    future_t = future_years - years[0] + 1
    prediction = selected_fit.get_prediction(
        make_design_matrix(future_t, selected_period)
    ).summary_frame(alpha=alpha)
    interval_rows = []
    interval_chart_rows = []
    selected_series = (
        "Линейная модель"
        if selected_model == "Линейная"
        else "Тригонометрическая модель"
    )
    for index, year in enumerate(future_years):
        mean_standard_error = float(prediction.iloc[index]["mean_se"])
        lower_prediction = float(prediction.iloc[index]["obs_ci_lower"])
        upper_prediction = float(prediction.iloc[index]["obs_ci_upper"])
        interval_rows.append(
            {
                "Год": int(year),
                "Прогноз, ц/га": format_number(
                    prediction.iloc[index]["mean"], 2
                ),
                "SE среднего": format_number(mean_standard_error, 3),
                "95% ДИ среднего": (
                    f"[{format_number(prediction.iloc[index]['mean_ci_lower'], 2)}; "
                    f"{format_number(prediction.iloc[index]['mean_ci_upper'], 2)}]"
                ),
                "SE прогноза": format_number(
                    np.sqrt(selected_fit.mse_resid + mean_standard_error**2), 3
                ),
                "95% интервал прогноза": (
                    f"[{format_number(lower_prediction, 2)}; "
                    f"{format_number(upper_prediction, 2)}]"
                ),
            }
        )
        interval_chart_rows.append(
            {
                "Год": int(year),
                "Нижняя граница": lower_prediction,
                "Верхняя граница": upper_prediction,
                "Ряд": selected_series,
            }
        )

    period_scores = score_periods(t, yields)
    best_bic_period = min(period_scores, key=lambda score: score[2])[0]
    period_table = pd.DataFrame(
        [
            {
                "Период T, лет": candidate,
                "RSS": format_number(rss, 4),
                "BIC": format_number(bic, 4),
                "Минимум BIC": "Да" if candidate == best_bic_period else "Нет",
                "Используется": "Да" if candidate == period else "Нет",
            }
            for candidate, rss, bic in period_scores
        ]
    )

    return {
        "model_summary": pd.DataFrame(summary_rows),
        "coefficients": pd.DataFrame(coefficient_rows),
        "autocorrelation": pd.DataFrame(autocorrelation_rows),
        "autocorrelation_metrics": autocorrelation_metrics,
        "normality": pd.DataFrame(normality_rows),
        "residual_shape": pd.DataFrame(shape_rows),
        "variance": pd.DataFrame(variance_rows),
        "forecast_intervals": pd.DataFrame(interval_rows),
        "forecast_band": pd.DataFrame(interval_chart_rows),
        "period_scores": period_table,
    }


def analyze_series(years, yields, validation_years, period_mode, manual_period, horizon):
    t = years - years[0] + 1
    validation_start = len(yields) - validation_years
    validation_rows = []

    for index in range(validation_start, len(yields)):
        train_t = t[:index]
        train_yields = yields[:index]
        test_t = t[index : index + 1]

        linear_coefficients = fit_model(train_t, train_yields)
        linear_prediction = float(predict(test_t, linear_coefficients)[0])

        if period_mode == "Автоподбор по BIC":
            fold_period = select_period(train_t, train_yields)
        else:
            fold_period = manual_period
        harmonic_coefficients = fit_model(train_t, train_yields, fold_period)
        harmonic_prediction = float(
            predict(test_t, harmonic_coefficients, fold_period)[0]
        )
        validation_rows.append(
            {
                "Год": int(years[index]),
                "Факт, ц/га": float(yields[index]),
                "Прогноз лин., ц/га": linear_prediction,
                "Прогноз триг., ц/га": harmonic_prediction,
                "Период T, лет": fold_period,
                "Ошибка лин., ц/га": float(yields[index] - linear_prediction),
                "Ошибка триг., ц/га": float(yields[index] - harmonic_prediction),
            }
        )
    validation = pd.DataFrame(validation_rows)
    linear_rmse, linear_mae = calculate_metrics(
        validation["Факт, ц/га"].to_numpy(),
        validation["Прогноз лин., ц/га"].to_numpy(),
    )
    harmonic_rmse, harmonic_mae = calculate_metrics(
        validation["Факт, ц/га"].to_numpy(),
        validation["Прогноз триг., ц/га"].to_numpy(),
    )
    selected_model = (
        "Тригонометрическая"
        if harmonic_rmse < linear_rmse
        else "Линейная"
    )

    if period_mode == "Автоподбор по BIC":
        final_period = select_period(t, yields)
    else:
        final_period = manual_period

    linear_coefficients = fit_model(t, yields)
    harmonic_coefficients = fit_model(t, yields, final_period)
    linear_fitted = predict(t, linear_coefficients)
    harmonic_fitted = predict(t, harmonic_coefficients, final_period)
    future_years = np.arange(years[-1] + 1, years[-1] + horizon + 1)
    future_t = future_years - years[0] + 1
    linear_forecast = predict(future_t, linear_coefficients)
    harmonic_forecast = predict(
        future_t, harmonic_coefficients, final_period
    )

    chart_data = pd.concat(
        [
            pd.DataFrame(
                {
                    "Год": years,
                    "Урожайность": yields,
                    "Ряд": "Фактические данные",
                }
            ),
            pd.DataFrame(
                {
                    "Год": np.concatenate([years, future_years]),
                    "Урожайность": np.concatenate(
                        [linear_fitted, linear_forecast]
                    ),
                    "Ряд": "Линейная модель",
                }
            ),
            pd.DataFrame(
                {
                    "Год": np.concatenate([years, future_years]),
                    "Урожайность": np.concatenate(
                        [harmonic_fitted, harmonic_forecast]
                    ),
                    "Ряд": "Тригонометрическая модель",
                }
            ),
        ],
        ignore_index=True,
    )
    forecast = pd.DataFrame(
        {
            "Год": future_years,
            "Линейный прогноз, ц/га": linear_forecast,
            "Тригонометрический прогноз, ц/га": harmonic_forecast,
            "Модель с меньшей ошибкой": selected_model,
        }
    )
    observed = pd.DataFrame({"Год": years, "Урожайность, ц/га": yields})
    annual_change = pd.DataFrame(
        {
            "Год": years[1:].astype(str),
            "Изменение к прошлому году, %": (
                (yields[1:] / yields[:-1] - 1) * 100
            ),
        }
    )
    cycle = harmonic_coefficients[2] * np.sin(
        2 * np.pi * t / final_period
    ) + harmonic_coefficients[3] * np.cos(
        2 * np.pi * t / final_period
    )
    cycle_data = pd.DataFrame(
        {"Год": years, "Циклическая составляющая, ц/га": cycle}
    )
    harmonic_amplitude = float(
        np.hypot(harmonic_coefficients[2], harmonic_coefficients[3])
    )
    diagnostics = calculate_statistical_diagnostics(
        years,
        yields,
        final_period,
        future_years,
        selected_model,
    )

    return {
        "validation": validation,
        "linear_rmse": linear_rmse,
        "linear_mae": linear_mae,
        "harmonic_rmse": harmonic_rmse,
        "harmonic_mae": harmonic_mae,
        "selected_model": selected_model,
        "period": final_period,
        "amplitude": harmonic_amplitude,
        "harmonic_r2": calculate_r_squared(yields, harmonic_fitted),
        "linear_r2": calculate_r_squared(yields, linear_fitted),
        "chart_data": chart_data,
        "forecast": forecast,
        "observed": observed,
        "annual_change": annual_change,
        "cycle_data": cycle_data,
        "harmonic_coefficients": harmonic_coefficients,
        "linear_coefficients": linear_coefficients,
        "diagnostics": diagnostics,
    }


st.html(
    """
    <section aria-label="Аналитика урожайности в Беларуси" style="
        position: relative;
        overflow: hidden;
        min-height: 220px;
        display: flex;
        align-items: center;
        padding: 2rem 2.5rem;
        margin-bottom: 1.25rem;
        border-radius: 24px;
        color: #ffffff;
        background:
            radial-gradient(ellipse at 82% 18%, rgba(139, 158, 232, 0.42), transparent 34%),
            radial-gradient(ellipse at 72% 120%, rgba(18, 30, 75, 0.92), transparent 48%),
            linear-gradient(112deg, #17234b 0%, #293b78 58%, #5269ad 100%);
        box-shadow: 0 14px 34px rgba(27, 42, 91, 0.16);
    ">
        <div aria-hidden="true" style="
            position: absolute;
            width: 360px;
            height: 360px;
            right: -80px;
            top: -190px;
            border: 1px solid rgba(255, 255, 255, 0.20);
            border-radius: 50%;
            box-shadow:
                0 0 0 22px rgba(255, 255, 255, 0.035),
                0 0 0 48px rgba(255, 255, 255, 0.03),
                0 0 0 78px rgba(255, 255, 255, 0.025);
        "></div>
        <div style="position: relative; z-index: 1; max-width: 760px;">
            <div style="
                margin-bottom: 0.8rem;
                color: #d7def7;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.14em;
            ">АГРОАНАЛИТИКА · РЕСПУБЛИКА БЕЛАРУСЬ</div>
            <h1 style="
                margin: 0;
                color: #ffffff;
                font-size: clamp(2rem, 4vw, 3.2rem);
                font-weight: 750;
                line-height: 1.08;
            ">Урожайность — под контролем</h1>
            <p style="
                max-width: 650px;
                margin: 0.9rem 0 0;
                color: #e2e7fb;
                font-size: 1rem;
                line-height: 1.55;
            ">Тренды, статистические проверки и осторожный прогноз
            урожайности зерновых культур</p>
        </div>
    </section>
    """,
    width="stretch",
)

with st.sidebar:
    st.header("Параметры анализа")
    uploaded_file = st.file_uploader(
        "Загрузить Excel-файл",
        type=["xlsx"],
        key="yield_file",
        help="В первой строке должны быть столбцы «Год» и «Урожайность, ц/га».",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        source_label = uploaded_file.name
    elif DATA_FILE.exists():
        file_bytes = DATA_FILE.read_bytes()
        source_label = DATA_FILE.name
    else:
        st.error("Положите файл «урожайность.xlsx» рядом с приложением.")
        st.stop()

try:
    years, yields = read_uploaded_data(file_bytes)
except (BadZipFile, OSError, ValueError, KeyError) as error:
    st.error(f"Не удалось прочитать данные: {error}")
    st.stop()

max_validation_years = min(8, len(yields) - MIN_TRAINING_LENGTH)
with st.sidebar:
    st.caption(f"Источник данных: {source_label}")
    if max_validation_years == MIN_VALIDATION_YEARS:
        validation_years = MIN_VALIDATION_YEARS
        st.caption(
            f"Для ряда из {len(yields)} лет окно проверки фиксировано: "
            f"{validation_years} года."
        )
    else:
        validation_years = st.slider(
            "Лет для проверки точности",
            min_value=MIN_VALIDATION_YEARS,
            max_value=max_validation_years,
            value=min(5, max_validation_years),
            key="validation_years",
            help="Проверка выполняется по очереди: каждый год прогнозируется "
            "по данным только предыдущих лет. Остаётся не менее семи "
            "наблюдений для оценки моделей и теста Бройша—Годфри порядка 2.",
        )
    period_mode = st.selectbox(
        "Выбор периода цикла",
        ["Автоподбор по BIC", "Задать вручную"],
        key="period_mode",
    )
    max_period = (len(yields) - validation_years) // 2
    manual_period = None
    if period_mode == "Задать вручную":
        if max_period == 3:
            manual_period = 3
            st.caption(
                "При доступном объёме обучающих данных для периода "
                "допустимо только T = 3 года."
            )
        else:
            manual_period = st.slider(
                "Период цикла T, лет",
                min_value=3,
                max_value=max_period,
                value=min(5, max_period),
                key="manual_period",
                help="Для подбора периода оставляется не менее двух циклов "
                "в первом обучающем отрезке.",
            )
    forecast_horizon = st.slider(
        "Горизонт прогноза, лет",
        min_value=1,
        max_value=10,
        value=3,
        key="forecast_horizon",
    )

try:
    result = analyze_series(
        years,
        yields,
        validation_years,
        period_mode,
        manual_period,
        forecast_horizon,
    )
except (ValueError, np.linalg.LinAlgError) as error:
    st.error(f"Не удалось построить модель: {error}")
    st.stop()

st.caption(
    f"Период данных: {years[0]}–{years[-1]} · "
    f"{len(years)} наблюдений · контрольный отрезок: "
    f"{validation_years} лет"
)

latest_row = st.columns(2)
with latest_row[0].container(border=True, height="stretch"):
    st.metric("Последняя урожайность", f"{yields[-1]:.1f} ц/га")
    st.caption(
        f"Изменение за год: {yields[-1] - yields[-2]:+.1f} ц/га"
    )
with latest_row[1].container(border=True, height="stretch"):
    st.metric("Лучшая модель", result["selected_model"])
    st.caption(
        f"RMSE {min(result['linear_rmse'], result['harmonic_rmse']):.2f} ц/га "
        f"на контрольных {validation_years} годах"
    )

model_row = st.columns(2)
with model_row[0].container(border=True, height="stretch"):
    st.metric("Период цикла", f"{result['period']} лет")
    st.caption(
        "Автоподбор по BIC"
        if period_mode == "Автоподбор по BIC"
        else "Период задан вручную"
    )
with model_row[1].container(border=True, height="stretch"):
    st.metric("Амплитуда цикла", f"{result['amplitude']:.2f} ц/га")
    st.caption("Оценка гармонической составляющей")

overview_tab, method_tab, validation_tab, data_tab, diagnostics_tab = st.tabs(
    [
        "Обзор",
        "Методика",
        "Точность",
        "Данные",
        "Формулы и проверки",
    ]
)

with overview_tab:
    with st.container(border=True):
        st.subheader("Урожайность, тренды и прогноз")
        chart = (
            alt.Chart(result["chart_data"])
            .mark_line(point=True)
            .encode(
                x=alt.X(
                    "Год:Q",
                    title="Год",
                    axis=alt.Axis(format="d", tickMinStep=1),
                ),
                y=alt.Y("Урожайность:Q", title="Урожайность, ц/га"),
                color=alt.Color("Ряд:N", title="Ряд данных"),
                tooltip=[
                    alt.Tooltip("Год:Q", format="d"),
                    "Ряд:N",
                    alt.Tooltip("Урожайность:Q", format=".2f"),
                ],
            )
            .properties(height=420)
        )
        forecast_band = (
            alt.Chart(result["diagnostics"]["forecast_band"])
            .mark_area(opacity=0.18)
            .encode(
                x=alt.X(
                    "Год:Q",
                    title="Год",
                    axis=alt.Axis(format="d", tickMinStep=1),
                ),
                y=alt.Y("Нижняя граница:Q", title="Урожайность, ц/га"),
                y2="Верхняя граница:Q",
                color=alt.Color("Ряд:N", legend=None),
                tooltip=[
                    alt.Tooltip("Год:Q", format="d"),
                    "Ряд:N",
                    alt.Tooltip("Нижняя граница:Q", format=".2f"),
                    alt.Tooltip("Верхняя граница:Q", format=".2f"),
                ],
            )
        )
        st.altair_chart(
            alt.layer(forecast_band, chart).resolve_scale(color="shared"),
            alt="Фактическая урожайность и прогнозы линейной и тригонометрической моделей",
        )
        st.caption(
            "Заштрихованная область — 95%-ный интервал прогноза выбранной модели."
        )

    left_column, right_column = st.columns(2)
    with left_column.container(border=True, height="stretch"):
        st.subheader("Изменение урожайности по годам")
        change_chart = (
            alt.Chart(result["annual_change"])
            .mark_bar()
            .encode(
                x=alt.X("Год:O", title="Год"),
                y=alt.Y(
                    "Изменение к прошлому году, %",
                    title="Изменение, %",
                ),
                tooltip=[
                    "Год:O",
                    alt.Tooltip(
                        "Изменение к прошлому году, %",
                        format=".2f",
                    ),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(
            change_chart,
            alt="Годовое процентное изменение урожайности",
        )
    with right_column.container(border=True, height="stretch"):
        st.subheader("Циклическая составляющая")
        cycle_chart = (
            alt.Chart(result["cycle_data"])
            .mark_line(point=True)
            .encode(
                x=alt.X(
                    "Год:Q",
                    title="Год",
                    axis=alt.Axis(format="d", tickMinStep=1),
                ),
                y=alt.Y(
                    "Циклическая составляющая, ц/га",
                    title="Отклонение, ц/га",
                ),
                tooltip=[
                    alt.Tooltip("Год:Q", format="d"),
                    alt.Tooltip(
                        "Циклическая составляющая, ц/га",
                        format=".2f",
                    ),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(
            cycle_chart,
            alt="Оценённая циклическая составляющая урожайности",
        )

    if result["selected_model"] == "Линейная":
        st.warning(
            "На выбранном контрольном периоде линейный тренд прогнозировал "
            "точнее. Тригонометрический тренд показан для исследования, но "
            "его цикл не следует трактовать как доказанную закономерность.",
            title="Интерпретация прогноза",
        )
    else:
        st.info(
            "Тригонометрическая модель показала меньшую ошибку на контрольном "
            "периоде. Короткий годовой ряд всё равно требует осторожности "
            "при интерпретации найденного цикла.",
            title="Интерпретация прогноза",
        )

with method_tab:
    st.subheader("Последовательность расчёта")
    with st.container(border=True):
        st.markdown("**Шаг 1. Подготовка данных**")
        st.write(
            f"Проверен годовой ряд за {years[0]}–{years[-1]} годы: "
            f"{len(years)} значений, пропусков и повторяющихся лет нет."
        )

    with st.container(border=True):
        st.markdown("**Шаг 2. Построение трендов**")
        st.latex(
            r"\hat y_t = \beta_0 + \beta_1 t + "
            r"\beta_2 \sin\left(\frac{2\pi t}{T}\right) + "
            r"\beta_3 \cos\left(\frac{2\pi t}{T}\right)"
        )
        st.write(
            "Линейная модель служит базой сравнения. Тригонометрическая "
            "модель добавляет одну гармонику с периодом T."
        )

    with st.container(border=True):
        st.markdown("**Шаг 3. Выбор периода цикла**")
        st.write(
            f"Используется период **{result['period']} года**. "
            + (
                "Автоподбор выполнен по информационному критерию BIC."
                if period_mode == "Автоподбор по BIC"
                else "Период выбран пользователем."
            )
        )
        st.write(
            f"Оценённая амплитуда циклической составляющей: "
            f"**{result['amplitude']:.2f} ц/га**."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Параметр": [
                        "β₀ — константа",
                        "β₁ — линейный тренд",
                        "β₂ — синус",
                        "β₃ — косинус",
                        "R² на всей выборке",
                    ],
                    "Оценка": [
                        *result["harmonic_coefficients"],
                        result["harmonic_r2"],
                    ],
                }
            ),
            hide_index=True,
            alt="Оценки коэффициентов тригонометрической модели",
        )

    with st.container(border=True):
        st.markdown("**Шаг 4. Проверка точности**")
        st.write(
            f"Модели сравниваются на последних {validation_years} годах "
            "с последовательным расширением обучающей выборки. "
            "Основной критерий — RMSE; дополнительный — MAE."
        )
        st.write(
            f"RMSE линейной модели: **{result['linear_rmse']:.2f} ц/га**; "
            f"RMSE тригонометрической: "
            f"**{result['harmonic_rmse']:.2f} ц/га**."
        )

    with st.container(border=True):
        st.markdown("**Шаг 5. Прогноз**")
        st.write(
            f"Обе модели переоценены на всём ряде. На контрольных "
            f"{validation_years} годах меньшую ошибку показала модель "
            f"«{result['selected_model']}». Ниже приведены прогнозы обеих моделей."
        )
        st.dataframe(
            result["forecast"],
            hide_index=True,
            alt="Прогноз урожайности по обеим моделям",
        )

with validation_tab:
    st.subheader("Прогнозы на контрольных годах")
    st.caption(
        "Каждый год спрогнозирован без использования его фактического "
        "значения при оценке коэффициентов."
    )
    if period_mode == "Автоподбор по BIC":
        first_validation = result["validation"].iloc[0]
        first_validation_year = int(first_validation["Год"])
        first_training_size = len(yields) - validation_years
        st.info(
            f"Для первого контрольного года ({first_validation_year}) BIC "
            f"подобрал T = {int(first_validation['Период T, лет'])} по "
            f"{first_training_size} предшествующим наблюдениям "
            f"({years[0]}–{first_validation_year - 1}). Факт за "
            f"{first_validation_year} год при этом не использовался. "
            "При прогнозе следующего года этот факт уже входит в обучающую "
            "выборку, поэтому минимум BIC и период T могут измениться. "
            "Для сравнения с постоянным периодом выберите в сайдбаре "
            "«Задать вручную».",
            title="Почему период T меняется",
        )
    else:
        st.info(
            f"При ручном выборе T = {result['period']} лет используется "
            "на каждом шаге проверки. Для сравнения с автоматическим "
            "подбором BIC выберите соответствующий режим в сайдбаре.",
            title="Проверка с фиксированным периодом",
        )
    st.dataframe(
        result["validation"],
        hide_index=True,
        alt="Фактическая урожайность, прогнозы и ошибки моделей на контрольных годах",
    )
    error_data = pd.concat(
        [
            result["validation"][["Год", "Ошибка лин., ц/га"]].rename(
                columns={"Ошибка лин., ц/га": "Ошибка"}
            ).assign(Модель="Линейная"),
            result["validation"][
                ["Год", "Ошибка триг., ц/га"]
            ].rename(
                columns={"Ошибка триг., ц/га": "Ошибка"}
            ).assign(Модель="Тригонометрическая"),
        ],
        ignore_index=True,
    )
    error_data["Год"] = error_data["Год"].astype(str)
    error_chart = (
        alt.Chart(error_data)
        .mark_bar()
        .encode(
            x=alt.X("Год:O", title="Год"),
            y=alt.Y("Ошибка:Q", title="Факт − прогноз, ц/га"),
            color=alt.Color("Модель:N", title="Модель"),
            xOffset="Модель:N",
            tooltip=[
                "Год:O",
                "Модель:N",
                alt.Tooltip("Ошибка:Q", format=".2f"),
            ],
        )
        .properties(height=340)
    )
    st.altair_chart(
        error_chart,
        alt="Ошибки прогнозов двух моделей на контрольных годах",
    )
    comparison = pd.DataFrame(
        {
            "Модель": ["Линейная", "Тригонометрическая"],
            "RMSE, ц/га": [result["linear_rmse"], result["harmonic_rmse"]],
            "MAE, ц/га": [result["linear_mae"], result["harmonic_mae"]],
            "R² на всей выборке": [
                result["linear_r2"],
                result["harmonic_r2"],
            ],
        }
    )
    st.dataframe(
        comparison,
        hide_index=True,
        alt="Сравнительные показатели качества моделей",
    )

with data_tab:
    st.subheader("Исходные значения")
    st.dataframe(
        result["observed"],
        hide_index=True,
        alt="Годовые значения урожайности из Excel-файла",
    )
    export_buffer = BytesIO()
    with pd.ExcelWriter(export_buffer, engine="openpyxl") as writer:
        result["observed"].to_excel(writer, sheet_name="Данные", index=False)
        result["validation"].to_excel(
            writer, sheet_name="Проверка моделей", index=False
        )
        result["forecast"].to_excel(
            writer, sheet_name="Прогноз", index=False
        )
        comparison.to_excel(writer, sheet_name="Сравнение", index=False)
        result["diagnostics"]["model_summary"].to_excel(
            writer, sheet_name="Значимость моделей", index=False
        )
        result["diagnostics"]["coefficients"].to_excel(
            writer, sheet_name="Тесты коэффициентов", index=False
        )
        result["diagnostics"]["autocorrelation"].to_excel(
            writer, sheet_name="Автокорреляция", index=False
        )
        result["diagnostics"]["normality"].to_excel(
            writer, sheet_name="Нормальность остатков", index=False
        )
        result["diagnostics"]["residual_shape"].to_excel(
            writer, sheet_name="Форма остатков", index=False
        )
        result["diagnostics"]["variance"].to_excel(
            writer, sheet_name="Гомоскедастичность", index=False
        )
        result["diagnostics"]["forecast_intervals"].to_excel(
            writer, sheet_name="Интервалы прогноза", index=False
        )
        result["diagnostics"]["period_scores"].to_excel(
            writer, sheet_name="Критерий BIC", index=False
        )
    st.download_button(
        "Скачать таблицы расчёта",
        data=export_buffer.getvalue(),
        file_name="анализ_урожайности.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        icon=":material/download:",
    )
    st.caption(
        "Поскольку наблюдения годовые, модель описывает многолетние "
        "циклические колебания, а не сезонность внутри года."
    )

with diagnostics_tab:
    st.subheader("Формулы расчёта")
    st.caption(
        "Формулы и проверки ниже рассчитаны по выбранному Excel-файлу и "
        "текущим настройкам анализа."
    )
    with st.container(border=True):
        st.markdown("**Время и уравнения тренда**")
        st.latex(r"t = 1,\ldots,n")
        st.latex(r"\hat y_t = \beta_0 + \beta_1 t")
        st.latex(
            r"\hat y_t = \beta_0 + \beta_1 t + "
            r"\beta_2 \sin\left(\frac{2\pi t}{T}\right) + "
            r"\beta_3 \cos\left(\frac{2\pi t}{T}\right)"
        )
        st.latex(
            r"\hat{\boldsymbol{\beta}} = "
            r"\arg\min_{\boldsymbol{\beta}} "
            r"\sum_{t=1}^{n}(y_t-\mathbf{x}_t^\mathsf{T}"
            r"\boldsymbol{\beta})^2"
        )
        linear = result["linear_coefficients"]
        harmonic = result["harmonic_coefficients"]
        st.markdown("**Оценённые уравнения для этого ряда**")
        st.latex(
            rf"\hat y_t = {linear[0]:.4f} + ({linear[1]:.4f})t"
        )
        st.latex(
            rf"\hat y_t = {harmonic[0]:.4f} + ({harmonic[1]:.4f})t "
            rf"+ ({harmonic[2]:.4f})\sin\left(\frac{{2\pi t}}{{{result['period']}}}\right) "
            rf"+ ({harmonic[3]:.4f})\cos\left(\frac{{2\pi t}}{{{result['period']}}}\right)"
        )

    with st.container(border=True):
        st.markdown("**Выбор периода, ошибки прогноза и качество подгонки**")
        st.latex(
            r"\mathrm{RSS} = \sum_{t=1}^{n}(y_t-\hat y_t)^2,\qquad "
            r"\mathrm{BIC} = n\ln(\mathrm{RSS}/n)+4\ln(n)"
        )
        st.latex(
            r"\hat T=\arg\min_{T\in\{3,\ldots,\lfloor n/2\rfloor\}}"
            r"\mathrm{BIC}(T)"
        )
        st.latex(
            r"\mathrm{RMSE}=\sqrt{\frac{1}{m}\sum_{t\in\mathcal{V}}"
            r"(y_t-\hat y_t)^2},\qquad "
            r"\mathrm{MAE}=\frac{1}{m}\sum_{t\in\mathcal{V}}"
            r"|y_t-\hat y_t|"
        )
        st.latex(
            r"R^2=1-\frac{\sum_{t=1}^{n}(y_t-\hat y_t)^2}"
            r"{\sum_{t=1}^{n}(y_t-\bar y)^2},\qquad "
            r"R^2_{\mathrm{adj}}=1-(1-R^2)\frac{n-1}{n-p}"
        )
        st.latex(
            r"\Delta_t=\left(\frac{y_t}{y_{t-1}}-1\right)\times100\%,"
            r"\quad t=2,\ldots,n,\qquad "
            r"C_t=\beta_2\sin(2\pi t/T)+\beta_3\cos(2\pi t/T),\qquad "
            r"A=\sqrt{\beta_2^2+\beta_3^2}"
        )
        st.caption(
            "t — номер года в ряду; n — число наблюдений; m — число "
            "контрольных прогнозов; p — число оцениваемых параметров "
            "(2 для линейной модели, 4 для тригонометрической). "
            "В BIC для тригонометрической модели k = 4."
        )
        st.markdown(
            f"Период расчёта: **{result['period']} лет**. "
            f"RMSE: линейная **{result['linear_rmse']:.3f}**, "
            f"тригонометрическая **{result['harmonic_rmse']:.3f} ц/га**. "
            f"По проверочному отрезку выбрана модель **{result['selected_model']}**."
        )
        period_scores = result["diagnostics"]["period_scores"]
        best_bic_period = int(
            period_scores.loc[
                period_scores["Минимум BIC"] == "Да", "Период T, лет"
            ].iloc[0]
        )
        if period_mode == "Автоподбор по BIC":
            st.success(
                f"Автоподбор: минимальный BIC соответствует T = "
                f"{best_bic_period} лет."
            )
        else:
            st.info(
                f"Задан вручную T = {result['period']} лет; минимум BIC "
                f"на полном ряду был бы при T = {best_bic_period} лет, "
                "но вручную заданный период не заменяется."
            )
        st.dataframe(
            period_scores,
            hide_index=True,
            alt="RSS и BIC для каждого проверенного периода цикла",
        )
        st.caption(
            "BIC сравнивает периоды для тригонометрической модели; "
            "критерий не доказывает существование природно-экономического цикла."
        )

    with st.container(border=True):
        st.markdown("**Формулы статистических тестов и интервалов**")
        st.latex(
            r"F=\frac{R^2/(p-1)}{(1-R^2)/(n-p)},\qquad "
            r"t_j=\frac{\hat\beta_j}{SE(\hat\beta_j)}"
        )
        st.latex(
            r"DW=\frac{\sum_{t=2}^{n}(e_t-e_{t-1})^2}"
            r"{\sum_{t=1}^{n}e_t^2},\qquad "
            r"LM_{BG}=nR^2_{\mathrm{aux}}\sim\chi^2(q)"
        )
        st.latex(r"LM_{BP}=nR^2_{\mathrm{aux}}\sim\chi^2(k)")
        st.latex(
            r"JB=\frac{n}{6}\left(S^2+\frac{K^2}{4}\right),\qquad "
            r"MSE=\frac{\mathrm{RSS}}{n-p}"
        )
        st.latex(
            r"W=\frac{\left(\sum_{i=1}^{n}a_i x_{(i)}\right)^2}"
            r"{\sum_{i=1}^{n}(x_i-\bar{x})^2}"
        )
        st.latex(
            r"SE_{\mathrm{mean}}=\sqrt{MSE\;x_0^\mathsf{T}"
            r"(X^\mathsf{T}X)^{-1}x_0}"
        )
        st.latex(
            r"SE_{\mathrm{pred}}=\sqrt{MSE\left(1+x_0^\mathsf{T}"
            r"(X^\mathsf{T}X)^{-1}x_0\right)}"
        )
        st.latex(
            r"\hat y_0\pm t_{0.975,n-p}SE_{\mathrm{mean}},\qquad "
            r"\hat y_0\pm t_{0.975,n-p}SE_{\mathrm{pred}}"
        )
        st.caption(
            "F-тест: p — число параметров модели, включая константу. "
            "В тесте Бройша—Годфри q — проверяемый порядок автокорреляции; "
            "в тесте Бройша—Пагана k — число регрессоров без константы. "
            "В формуле Харке—Бера S — асимметрия, K — эксцесс. "
            "В статистике Шапиро—Уилка aᵢ — табличные коэффициенты, "
            "x₍ᵢ₎ — упорядоченные остатки. В формулах интервалов X — матрица "
            "регрессоров, x₀ — вектор регрессоров для прогнозируемого года. "
            "Первый интервал относится к среднему тренду, второй — к "
            "будущему наблюдению."
        )

    st.header("Проверка статистической адекватности")
    st.caption(
        "Уровень значимости α = 0,05. «Удовлетворительно» означает, что "
        "проверка не выявила статистически значимой проблемы; это не является "
        "доказательством истинности предпосылки."
    )
    with st.container(border=True):
        st.subheader("Значимость уравнений")
        st.markdown(
            "F-тест значимости уравнения регрессии в целом проверяет "
            "H₀: все коэффициенты наклона равны 0. При p-value < 0,05 "
            "уравнение статистически значимо."
        )
        st.dataframe(
            result["diagnostics"]["model_summary"],
            hide_index=True,
            alt="F-тесты и скорректированный R-квадрат моделей",
        )
    with st.container(border=True):
        st.subheader("Значимость отдельных коэффициентов")
        st.markdown(
            "t-тест проверяет гипотезу H₀: βⱼ = 0. Незначимые коэффициенты гармоник "
            "означают, что циклическая часть не получила достаточного "
            "статистического подтверждения на выбранном уровне."
        )
        st.dataframe(
            result["diagnostics"]["coefficients"],
            hide_index=True,
            alt="Оценки, стандартные ошибки и t-тесты коэффициентов",
        )
    st.info(
        "Проверка совместной значимости двух гармонических коэффициентов "
        "β₂ и β₃ также включена в таблицу F-тестов. Для автоподбора "
        "периода p-value условны относительно найденного T и не учитывают "
        "неопределённость перебора периодов.",
        title="Примечание к интерпретации результатов",
    )
    with st.container(border=True):
        st.subheader("Автокорреляция остатков")
        st.markdown(
            "Нулевая гипотеза теста Бройша—Годфри: автокорреляции до "
            "указанного порядка нет. При p-value < 0,05 нулевая гипотеза "
            "отвергается. "
            "DW приведён как дополнительный показатель и сам по себе "
            "не заменяет тест BG."
        )
        linear_serial = result["diagnostics"]["autocorrelation_metrics"][
            "Линейная"
        ]
        harmonic_serial = result["diagnostics"]["autocorrelation_metrics"][
            "Тригонометрическая"
        ]
        linear_bg1_p = linear_serial["BG1 p-value"]
        linear_bg2_p = linear_serial["BG2 p-value"]
        linear_bg_summary = (
            "Оба теста BG не выявляют значимой автокорреляции при α = 0,05."
            if linear_bg1_p is not None
            and linear_bg2_p is not None
            and linear_bg1_p >= 0.05
            and linear_bg2_p >= 0.05
            else (
                "По крайней мере один тест BG выявляет автокорреляцию."
                if linear_bg1_p is not None
                and linear_bg2_p is not None
                else "Один или оба теста BG не оценены; вывод по ним сделать нельзя."
            )
        )
        linear_dw_summary = (
            "DW ниже 2 может быть ориентировочным сигналом положительной "
            "автокорреляции; критические границы DW здесь не рассчитывались, "
            "поэтому вывод следует трактовать осторожно."
            if linear_serial["DW"] < 2
            else "DW не указывает на положительную автокорреляцию."
        )
        st.markdown(
            f"**Линейная модель:** DW = {format_number(linear_serial['DW'], 3)}; "
            f"BG(1): p = {format_p_value(linear_bg1_p) if linear_bg1_p is not None else 'не оценён'}; "
            f"BG(2): p = {format_p_value(linear_bg2_p) if linear_bg2_p is not None else 'не оценён'}. "
            f"{linear_bg_summary} {linear_dw_summary}"
        )
        harmonic_bg1_p = harmonic_serial["BG1 p-value"]
        st.markdown(
            f"**Тригонометрическая модель:** DW = "
            f"{format_number(harmonic_serial['DW'], 3)}; BG(1): "
            f"p = {format_p_value(harmonic_bg1_p) if harmonic_bg1_p is not None else 'не оценён'}; "
            f"BG(2): p = "
            f"{format_p_value(harmonic_serial['BG2 p-value']) if harmonic_serial['BG2 p-value'] is not None else 'не оценён'}. "
            + (
                "BG(1) не оценён, поэтому вывод об автокорреляции не делается."
                if harmonic_bg1_p is None
                else (
                    "BG(1) выявляет автокорреляцию остатков."
                    if harmonic_bg1_p < 0.05
                    else "BG(1) не выявляет значимой автокорреляции."
                )
            )
        )
        st.dataframe(
            result["diagnostics"]["autocorrelation"],
            hide_index=True,
            alt="Статистика Дарбина—Уотсона и тест Бройша—Годфри",
        )
        st.caption(
            "«Не оценён» означает, что вспомогательная регрессия BG не имеет "
            "полного ранга или остаточных степеней свободы; это не подтверждает "
            "отсутствие автокорреляции."
        )
    with st.container(border=True):
        st.subheader("Нормальность остатков")
        st.markdown(
            "Шапиро—Уилк и Харке—Бера проверяют нормальность остатков. "
            "При p-value ≥ 0,05 нормальность не отвергается; при малом "
            "объёме ряда это не доказывает нормальность."
        )
        st.dataframe(
            result["diagnostics"]["normality"],
            hide_index=True,
            alt="Проверки нормальности и форма распределения остатков",
        )
        st.dataframe(
            result["diagnostics"]["residual_shape"],
            hide_index=True,
            alt="Асимметрия и эксцесс остатков моделей",
        )
    with st.container(border=True):
        st.subheader("Постоянство дисперсии остатков")
        st.markdown(
            "Тест Бройша—Пагана проверяет гомоскедастичность. "
            "p-value ≥ 0,05 — нет оснований отвергать постоянство "
            "дисперсии; p-value < 0,05 — выявлены признаки гетероскедастичности."
        )
        st.dataframe(
            result["diagnostics"]["variance"],
            hide_index=True,
            alt="Тест Бройша—Пагана на гетероскедастичность",
        )
    with st.container(border=True):
        st.subheader("Доверительные интервалы и интервалы прогноза")
        st.markdown(
            "Доверительный интервал отражает неопределённость среднего "
            "тренда; интервал прогноза дополнительно включает случайную "
            "ошибку будущего наблюдения и поэтому шире."
        )
        st.dataframe(
            result["diagnostics"]["forecast_intervals"],
            hide_index=True,
            alt="95-процентные доверительные интервалы тренда и прогноза",
        )
    st.warning(
        "Интервалы и p-value рассчитаны по классическим предпосылкам МНК. "
        "Если тесты указывают на автокорреляцию или гетероскедастичность, "
        "выводы и интервалы следует интерпретировать осторожно. "
        "Для уточнения стандартных ошибок при автокорреляции применяют "
        "робастную ковариационную матрицу Ньюи—Уэста (HAC) или явно "
        "моделируют ошибки, например процессом AR(1); здесь эти поправки "
        "не применяются. В тригонометрической модели используется одна "
        "гармоника (синус и косинус одной частоты); добавление гармоник "
        "на коротком ряду повышает риск переобучения. "
        "Тесты на нормальность и дисперсию не заменяют прогнозную проверку "
        "RMSE и MAE.",
        title="Ограничения метода",
    )
