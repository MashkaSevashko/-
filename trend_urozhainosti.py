from math import isfinite, log, sqrt
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Font


INPUT_FILE = Path(__file__).with_name("урожайность.xlsx")
OUTPUT_FILE = Path(__file__).with_name("результаты_урожайности.xlsx")
VALIDATION_YEARS = 5
FORECAST_YEARS = 3
MIN_SERIES_LENGTH = 10
MIN_TRAINING_LENGTH = 7
MIN_VALIDATION_YEARS = 3


def load_yield_data(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    header = {
        str(cell.value).strip().lower(): cell.column
        for cell in sheet[1]
        if cell.value is not None
    }

    year_column = next(
        (column for name, column in header.items() if name in {"год", "year"}),
        None,
    )
    yield_column = next(
        (
            column
            for name, column in header.items()
            if name.startswith("урожайность") or name.startswith("yield")
        ),
        None,
    )
    if year_column is None or yield_column is None:
        raise ValueError(
            "В первой строке Excel должны быть столбцы «Год» и "
            "«Урожайность, ц/га»."
        )

    observations = []
    for row in sheet.iter_rows(min_row=2, values_only=True):
        year_value = row[year_column - 1]
        yield_value = row[yield_column - 1]
        if year_value is None and yield_value is None:
            continue
        try:
            year = int(year_value)
            value = float(yield_value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Некорректная запись в Excel: год={year_value!r}, "
                f"урожайность={yield_value!r}."
            ) from error
        if not isfinite(value):
            raise ValueError(f"Некорректная урожайность за {year} год.")
        observations.append((year, value))
    workbook.close()

    observations.sort()
    years = np.array([item[0] for item in observations], dtype=int)
    yields = np.array([item[1] for item in observations], dtype=float)

    if len(years) < MIN_SERIES_LENGTH:
        raise ValueError(
            f"Для анализа нужно не менее {MIN_SERIES_LENGTH} годовых "
            "наблюдений."
        )
    if len(set(years)) != len(years):
        raise ValueError("В таблице есть повторяющиеся годы.")
    if not np.all(np.diff(years) == 1):
        raise ValueError("Годы в ряду должны идти подряд, без пропусков.")

    return years, yields


def make_design_matrix(t, period=None):
    columns = [np.ones_like(t, dtype=float), t]
    if period is not None:
        angle = 2 * np.pi * t / period
        columns.extend([np.sin(angle), np.cos(angle)])
    return np.column_stack(columns)


def fit_model(t, values, period=None):
    design = make_design_matrix(t, period)
    coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    return coefficients


def predict(t, coefficients, period=None):
    return make_design_matrix(t, period) @ coefficients


def score_periods(t, values):
    max_period = len(values) // 2
    if max_period < 3:
        raise ValueError("Недостаточно данных для подбора периода цикла.")

    scores = []
    for period in range(3, max_period + 1):
        coefficients = fit_model(t, values, period)
        residuals = values - predict(t, coefficients, period)
        rss = max(float(np.sum(residuals**2)), np.finfo(float).tiny)
        bic = len(values) * log(rss / len(values)) + 4 * log(len(values))
        scores.append((period, rss, bic))
    return scores


def select_period(t, values):
    return min(score_periods(t, values), key=lambda score: score[2])[0]


def calculate_metrics(actual, predicted_values):
    errors = actual - predicted_values
    rmse = sqrt(float(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    return rmse, mae


def backtest(years, yields):
    t = years - years[0] + 1
    validation_years = min(
        VALIDATION_YEARS, len(yields) - MIN_TRAINING_LENGTH
    )
    validation_start = len(yields) - validation_years
    rows = []

    for index in range(validation_start, len(yields)):
        train_t = t[:index]
        train_yields = yields[:index]
        test_t = t[index : index + 1]

        linear_coefficients = fit_model(train_t, train_yields)
        linear_forecast = float(
            predict(test_t, linear_coefficients)[0]
        )

        period = select_period(train_t, train_yields)
        harmonic_coefficients = fit_model(train_t, train_yields, period)
        harmonic_forecast = float(
            predict(test_t, harmonic_coefficients, period)[0]
        )
        rows.append(
            (
                int(years[index]),
                float(yields[index]),
                linear_forecast,
                harmonic_forecast,
                period,
            )
        )
    return rows


def style_sheet(sheet):
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for column_cells in sheet.columns:
        width = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in column_cells
        )
        letter = column_cells[0].column_letter
        sheet.column_dimensions[letter].width = min(max(width + 2, 12), 36)
    sheet.freeze_panes = "A2"


def save_results(years, yields, validation_rows, selected_model):
    t = years - years[0] + 1
    linear_coefficients = fit_model(t, yields)
    harmonic_period = select_period(t, yields)
    harmonic_coefficients = fit_model(t, yields, harmonic_period)
    linear_fitted = predict(t, linear_coefficients)
    harmonic_fitted = predict(t, harmonic_coefficients, harmonic_period)

    workbook = Workbook()
    data_sheet = workbook.active
    data_sheet.title = "Данные и график"
    data_sheet.append(
        [
            "Год",
            "Фактическая урожайность, ц/га",
            "Линейный тренд",
            "Тригонометрический тренд",
            "Линейный прогноз",
            "Тригонометрический прогноз",
        ]
    )

    future_years = [int(years[-1] + step) for step in range(1, FORECAST_YEARS + 1)]
    future_t = np.array(
        [year - years[0] + 1 for year in future_years], dtype=float
    )
    linear_forecast = predict(future_t, linear_coefficients)
    harmonic_forecast = predict(
        future_t, harmonic_coefficients, harmonic_period
    )
    selected_forecast = (
        harmonic_forecast
        if selected_model == "Тригонометрическая"
        else linear_forecast
    )

    for index, year in enumerate(years):
        data_sheet.append(
            [
                int(year),
                float(yields[index]),
                float(linear_fitted[index]),
                float(harmonic_fitted[index]),
                float(yields[index]) if index == len(years) - 1 else None,
                float(yields[index]) if index == len(years) - 1 else None,
            ]
        )
    for year, linear_value, harmonic_value in zip(
        future_years, linear_forecast, harmonic_forecast
    ):
        data_sheet.append(
            [year, None, None, None, float(linear_value), float(harmonic_value)]
        )

    chart = LineChart()
    chart.title = "Урожайность: фактические данные, тренды и прогноз"
    chart.y_axis.title = "Урожайность, ц/га"
    chart.x_axis.title = "Год"
    chart.style = 13
    chart.height = 9
    chart.width = 18
    data = Reference(
        data_sheet,
        min_col=2,
        max_col=6,
        min_row=1,
        max_row=data_sheet.max_row,
    )
    categories = Reference(
        data_sheet, min_col=1, min_row=2, max_row=data_sheet.max_row
    )
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(categories)
    data_sheet.add_chart(chart, "G2")

    comparison_sheet = workbook.create_sheet("Сравнение моделей")
    comparison_sheet.append(
        ["Год", "Факт, ц/га", "Линейный прогноз", "Тригонометрический прогноз", "Период T, лет"]
    )
    for row in validation_rows:
        comparison_sheet.append(list(row))

    linear_rmse, linear_mae = calculate_metrics(
        np.array([row[1] for row in validation_rows]),
        np.array([row[2] for row in validation_rows]),
    )
    harmonic_rmse, harmonic_mae = calculate_metrics(
        np.array([row[1] for row in validation_rows]),
        np.array([row[3] for row in validation_rows]),
    )
    comparison_sheet.append([])
    comparison_sheet.append(["Модель", "RMSE, ц/га", "MAE, ц/га"])
    comparison_sheet.append(["Линейная", linear_rmse, linear_mae])
    comparison_sheet.append(["Тригонометрическая", harmonic_rmse, harmonic_mae])
    comparison_sheet.append([])
    comparison_sheet.append(["Выбрана для прогноза", selected_model])
    comparison_sheet.append(["Период тригонометрического тренда по всем данным, лет", harmonic_period])

    forecast_sheet = workbook.create_sheet("Прогноз")
    forecast_sheet.append(
        [
            "Год",
            "Линейный прогноз, ц/га",
            "Тригонометрический прогноз, ц/га",
            "Выбрана по проверке",
        ]
    )
    for year, linear_value, harmonic_value in zip(
        future_years, linear_forecast, harmonic_forecast
    ):
        forecast_sheet.append(
            [
                year,
                float(linear_value),
                float(harmonic_value),
                selected_model,
            ]
        )

    for sheet in workbook.worksheets:
        style_sheet(sheet)
    workbook.save(OUTPUT_FILE)
    return (
        future_years,
        selected_forecast,
        linear_rmse,
        harmonic_rmse,
        harmonic_period,
    )


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Не найден файл с данными: {INPUT_FILE.name}. "
            "Положите его рядом со скриптом."
        )

    years, yields = load_yield_data(INPUT_FILE)
    validation_rows = backtest(years, yields)
    actual = np.array([row[1] for row in validation_rows])
    linear_predictions = np.array([row[2] for row in validation_rows])
    harmonic_predictions = np.array([row[3] for row in validation_rows])
    linear_rmse, _ = calculate_metrics(actual, linear_predictions)
    harmonic_rmse, _ = calculate_metrics(actual, harmonic_predictions)

    selected_model = (
        "Тригонометрическая"
        if harmonic_rmse < linear_rmse
        else "Линейная"
    )
    future_years, future_predictions, _, _, final_period = save_results(
        years,
        yields,
        validation_rows,
        selected_model,
    )

    print(f"Данные: {years[0]}–{years[-1]}, наблюдений: {len(years)}")
    print(f"RMSE линейной модели: {linear_rmse:.2f} ц/га")
    print(f"RMSE тригонометрической модели: {harmonic_rmse:.2f} ц/га")
    print(f"Выбрана для прогноза: {selected_model}")
    print(f"Период тригонометрического тренда: {final_period} лет")
    print("\nПрогноз:")
    for year, value in zip(future_years, future_predictions):
        print(f"{year}: {value:.2f} ц/га")
    print(f"\nРезультаты сохранены в файле: {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
