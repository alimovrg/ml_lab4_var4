# Лабораторная работа 4. Вариант 4 (Поиск пульсаров: SVM + метод главных компонент)
# НИЯУ МИФИ, Кафедра финансового мониторинга (75). Машинное обучение, Семестр 1.
#
# Набор данных: https://www.kaggle.com/datasets/mikejmorningstar/pulsar-star  (файл pulsar_stars.csv)
# Положите pulsar_stars.csv в одну папку с этим скриптом и запустите (F5 в IDLE).

import glob
import math
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn import svm
from sklearn import decomposition
from sklearn.model_selection import train_test_split

# Широкий вывод таблиц в консоль
pd.set_option('display.max_columns', 2000)
pd.set_option('display.width', 2000)

# Работаем в папке скрипта (результаты сохраняются рядом с ним)
try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass

CSV_FILE = "pulsar_stars.csv"
if not os.path.exists(CSV_FILE):
    found = glob.glob("*pulsar*.csv") + glob.glob("*htru*.csv")
    if found:
        CSV_FILE = found[0]
    else:
        print("ОШИБКА: файл pulsar_stars.csv не найден в папке:", os.path.abspath("."))
        print("Скачайте его: https://www.kaggle.com/datasets/mikejmorningstar/pulsar-star")
        raise SystemExit(1)

RANDOM_STATE = 22222   # фиксируем датчик случайных чисел (как в ЛР3 - то же разбиение)

# ===========================================================================
# ЗАДАНИЕ 1. Что за данные и какой атрибут - метка класса
# ===========================================================================
print("=" * 80)
print("ЗАДАНИЕ 1. Знакомство с набором данных")
print("=" * 80)

raw_table = pd.read_csv(CSV_FILE, sep=",")
# В файле Kaggle перед названиями 8 столбцов стоят пробелы - убираем
raw_table.columns = [col.strip() for col in raw_table.columns]

print("Строк (кандидатов-сигналов):", len(raw_table), " Столбцов:", len(raw_table.columns))
print(raw_table.head(5))
print("\nПропуски (NaN) по столбцам:")
print(raw_table.isna().sum())

target_col = "target_class"
feature_cols = [col for col in raw_table.columns if col != target_col]

class_counts = raw_table[target_col].value_counts()
class_shares = raw_table[target_col].value_counts(normalize=True) * 100
print(f"\nМетка класса: '{target_col}'")
print(f"  0 - радиопомеха (шум):  {class_counts[0]} ({class_shares[0]:.2f}%)")
print(f"  1 - настоящий пульсар:  {class_counts[1]} ({class_shares[1]:.2f}%)")

# ===========================================================================
# ЗАДАНИЕ 2. DataFrame с правильными типами столбцов
# ===========================================================================
print("\n" + "=" * 80)
print("ЗАДАНИЕ 2. Типы данных столбцов")
print("=" * 80)

# 8 признаков - количественная шкала -> float64; метка - номинальная шкала -> int64
dtype_map = {col: "float64" for col in feature_cols}
dtype_map[target_col] = "int64"
table = raw_table.astype(dtype_map)
print(table.dtypes)

# ===========================================================================
# ЗАДАНИЕ 3. Стандартизация (метку класса не трогаем!)
# ===========================================================================
print("\n" + "=" * 80)
print("ЗАДАНИЕ 3. Стандартизация признаков")
print("=" * 80)

scaler_std = preprocessing.StandardScaler()
x = scaler_std.fit_transform(table[feature_cols])
table[feature_cols] = x

print("Среднее признаков (должно быть ~0):")
print(table[feature_cols].mean().round(6))
print("Стандартное отклонение признаков (должно быть ~1):")
print(table[feature_cols].std(ddof=0).round(6))

# ===========================================================================
# ЗАДАНИЕ 4. Обучающая и тестовая выборки 6 к 4
# ===========================================================================
print("\n" + "=" * 80)
print("ЗАДАНИЕ 4. Разделение 60% / 40%")
print("=" * 80)

train_table, test_table = train_test_split(
    table, test_size=0.4, random_state=RANDOM_STATE, stratify=table[target_col]
)
train_table = train_table.reset_index(drop=True)
test_table = test_table.reset_index(drop=True)

n_train = len(train_table)
n_test = len(test_table)
total_test_pulsars = int((test_table[target_col] == 1).sum())
print(f"train_table: {n_train} строк, доля пульсаров {(train_table[target_col] == 1).mean() * 100:.2f}%")
print(f"test_table:  {n_test} строк, доля пульсаров {(test_table[target_col] == 1).mean() * 100:.2f}% "
      f"({total_test_pulsars} пульсаров)")


# ---------------------------------------------------------------------------
# Вспомогательная функция: обучить SVM и посчитать всё, что нужно для выбора.
# Метрики sklearn.metrics НЕ используем (их ещё не проходили): только score и
# фильтрация DataFrame, как в лекциях.
# ---------------------------------------------------------------------------
def fit_and_evaluate(Xtr, ytr, Xte, yte, **params):
    clf = svm.SVC(cache_size=1000, **params)
    t0 = time.time()
    clf.fit(Xtr, ytr)
    fit_time = time.time() - t0

    train_acc = clf.score(Xtr, ytr)
    res = clf.predict(Xte)
    test_acc = float((res == yte.values).mean())      # то же, что clf.score(Xte, yte)

    r_test = 1.0 - test_acc                            # ошибка классификации R(t)
    se_r = math.sqrt(r_test * (1.0 - r_test) / len(yte))   # стандартная ошибка (Лекция 5)

    found = int(((yte.values == 1) & (res == 1)).sum())        # найденные пульсары
    false_alarms = int(((yte.values == 0) & (res == 1)).sum())  # ложные тревоги
    return clf, {
        "n_sv": int(clf.n_support_.sum()),             # число опорных векторов = сложность модели
        "train_acc_%": round(train_acc * 100, 2),
        "test_acc_%": round(test_acc * 100, 2),
        "gap_%": round((train_acc - test_acc) * 100, 2),
        "R_test": round(r_test, 5),
        "SE_R": round(se_r, 5),
        "pulsars_found": found,
        "pulsars_missed": int((yte.values == 1).sum()) - found,
        "false_alarms": false_alarms,
        "fit_sec": round(fit_time, 2),
    }


def select_by_1se(df, size_col):
    """(1-SE)-правило (Лекция 5): среди моделей с ошибкой R <= R_min + SE
    выбираем самую простую (минимум size_col). Вырожденные модели, не нашедшие
    ни одного пульсара, исключаем."""
    ok = df[df["pulsars_found"] > 0]
    r_min = ok["R_test"].min()
    se_at_min = ok.loc[ok["R_test"].idxmin(), "SE_R"]
    border = r_min + se_at_min
    df = df.copy()
    df["in_1SE"] = (df["pulsars_found"] > 0) & (df["R_test"] <= border)
    best = df[df["in_1SE"]].sort_values(by=[size_col, "R_test", "gap_%"]).iloc[0]
    return df, best, r_min, border


Xtr = train_table[feature_cols]
ytr = train_table[target_col]
Xte = test_table[feature_cols]
yte = test_table[target_col]

# ===========================================================================
# ЗАДАНИЕ 5. Подбор SVM-классификатора: kernel, gamma, coef0, degree, C
# ===========================================================================
print("\n" + "=" * 80)
print("ЗАДАНИЕ 5. Перебор параметров SVM (kernel, gamma, coef0, degree, C)")
print("=" * 80)

# Значения по рекомендации методички: gamma - scale/auto, coef0 и degree не больше 4
C_list = [0.1, 1, 10]
gamma_list = ["scale", "auto"]
coef0_list = [0, 1, 2]
degree_list = [2, 3, 4]

# Какие параметры реально влияют на каждое ядро (лекция 6):
#   linear:  C
#   rbf:     C, gamma
#   poly:    C, gamma, coef0, degree
#   sigmoid: C, gamma, coef0
grid = []
for C in C_list:
    grid.append(dict(kernel="linear", C=C))
    for g in gamma_list:
        grid.append(dict(kernel="rbf", C=C, gamma=g))
        for c0 in coef0_list:
            grid.append(dict(kernel="sigmoid", C=C, gamma=g, coef0=c0))
            for d in degree_list:
                grid.append(dict(kernel="poly", C=C, gamma=g, coef0=c0, degree=d))

print(f"Всего моделей для обучения: {len(grid)}. Это займёт несколько минут...\n")

rows = []
models = {}
t_start = time.time()
for i, params in enumerate(grid, start=1):
    clf, info = fit_and_evaluate(Xtr, ytr, Xte, yte, **params)
    row = {"kernel": params["kernel"], "C": params["C"],
           "gamma": params.get("gamma", "-"), "coef0": params.get("coef0", "-"),
           "degree": params.get("degree", "-")}
    row.update(info)
    rows.append(row)
    models[i - 1] = (params, clf)
    if i % 10 == 0 or i == len(grid):
        print(f"  обучено {i}/{len(grid)}  (прошло {time.time() - t_start:.0f} c)")

results_df = pd.DataFrame(rows)
results_df, best_row, r_min, border = select_by_1se(results_df, "n_sv")
best_idx = best_row.name
best_params, best_clf = models[best_idx]

print("\nТоп-10 моделей по ошибке на тесте:")
print(results_df.sort_values(["R_test", "n_sv"]).head(10).to_string(index=False))

print("\nЛучшая по точности для каждого ядра:")
print(results_df.sort_values("R_test").groupby("kernel", sort=False).head(1).to_string(index=False))

results_df.to_csv("lab4_svm_results.csv", sep=";", index=False, encoding="utf-8-sig")

best_by_acc = results_df.sort_values(["R_test", "n_sv"]).iloc[0]

print("\n" + "-" * 80)
print("ВЫБОР ЛУЧШЕГО SVM ПО (1-SE)-ПРАВИЛУ")
print("-" * 80)
print(f"Минимальная ошибка на тесте R_min = {r_min:.5f}; граница R_min + SE = {border:.5f}")
print(f"Моделей внутри коридора: {int(results_df['in_1SE'].sum())} из {len(results_df)}")
print(f"Выбрана самая простая (мин. число опорных векторов):")
print(f"  kernel={best_row['kernel']}, C={best_row['C']}, gamma={best_row['gamma']}, "
      f"coef0={best_row['coef0']}, degree={best_row['degree']}")
print(f"  опорных векторов: {int(best_row['n_sv'])} из {n_train}")
print(f"  точность train/test: {best_row['train_acc_%']}% / {best_row['test_acc_%']}%  "
      f"(разрыв {best_row['gap_%']}%)")
print(f"  найдено пульсаров: {int(best_row['pulsars_found'])} из {total_test_pulsars}, "
      f"ложных тревог: {int(best_row['false_alarms'])}")

# Для справки - "глупая" модель, всегда отвечающая "шум":
baseline = (yte == 0).mean() * 100
print(f"\nСправка: модель 'всегда шум' даёт {baseline:.2f}% верных ответов и 0 найденных пульсаров")

# ===========================================================================
# ЗАДАНИЕ 6. Метод главных компонент + повторное построение SVM
# ===========================================================================
print("\n" + "=" * 80)
print("ЗАДАНИЕ 6. Метод главных компонент (PCA)")
print("=" * 80)

# Сначала полный PCA (8 компонент) на обучающей выборке - смотрим доли дисперсии
pca_full = decomposition.PCA(n_components=len(feature_cols), random_state=RANDOM_STATE)
pca_full.fit(Xtr)
var_ratio = pca_full.explained_variance_ratio_
cum_var = np.cumsum(var_ratio)

var_table = pd.DataFrame({
    "component": ["PC%d" % (k + 1) for k in range(len(var_ratio))],
    "variance_%": (var_ratio * 100).round(2),
    "cumulative_%": (cum_var * 100).round(2),
})
print(var_table.to_string(index=False))
n_var95 = int(np.argmax(cum_var >= 0.95) + 1)
print(f"\nПо накопленной дисперсии >= 95% достаточно компонент: {n_var95}")

# Для каждого числа компонент n = 1..8: PCA на train, transform на test,
# SVM с параметрами, выбранными в задании 5.
pca_rows = []
pca_models = {}
for n in range(1, len(feature_cols) + 1):
    pca = decomposition.PCA(n_components=n, random_state=RANDOM_STATE)
    Ztr = pca.fit_transform(Xtr)
    Zte = pca.transform(Xte)
    clf, info = fit_and_evaluate(Ztr, ytr, Zte, yte, **best_params)
    row = {"n_components": n, "variance_%": round(pca.explained_variance_ratio_.sum() * 100, 2)}
    row.update(info)
    pca_rows.append(row)
    pca_models[n] = (pca, clf)

pca_df = pd.DataFrame(pca_rows)
print("\nSVM с параметрами из задания 5 на n главных компонентах:")
print(pca_df.to_string(index=False))

# Число компонент выбираем тем же (1-SE)-правилом: наименьшее n в коридоре ошибки
pca_df, pca_best, pca_rmin, pca_border = select_by_1se(pca_df, "n_components")
n_best = int(pca_best["n_components"])
pca_df.to_csv("lab4_pca_results.csv", sep=";", index=False, encoding="utf-8-sig")

# Дополнительно: можно ли улучшить, заново подобрав kernel/C на выбранных компонентах?
pca_sel, _ = pca_models[n_best]
Ztr_b = pca_sel.transform(Xtr)
Zte_b = pca_sel.transform(Xte)
re_rows = []
for params in [dict(kernel="linear", C=1), dict(kernel="rbf", C=1, gamma="scale"),
               dict(kernel="rbf", C=10, gamma="scale"),
               dict(kernel="poly", C=1, gamma="scale", coef0=1, degree=3),
               dict(kernel="sigmoid", C=1, gamma="scale", coef0=0)]:
    _, info = fit_and_evaluate(Ztr_b, ytr, Zte_b, yte, **params)
    row = {"params": str(params)}
    row.update(info)
    re_rows.append(row)
re_df = pd.DataFrame(re_rows)
print(f"\nКонтроль: другие ядра на {n_best} главных компонентах:")
print(re_df[["params", "n_sv", "test_acc_%", "pulsars_found", "false_alarms"]].to_string(index=False))

# Нагрузки (вклад исходных признаков в первые компоненты)
loadings = pd.DataFrame(pca_full.components_[:3].T, index=feature_cols,
                        columns=["PC1", "PC2", "PC3"]).round(3)
print("\nНагрузки признаков на первые 3 компоненты:")
print(loadings)

print("\n" + "-" * 80)
print("ИТОГ ПО PCA")
print("-" * 80)
print(f"Выбрано главных компонент: {n_best} из {len(feature_cols)} (накопленная дисперсия "
      f"{pca_best['variance_%']}%)")
print(f"SVM без PCA: тест {best_row['test_acc_%']}%, опорных векторов {int(best_row['n_sv'])}, "
      f"найдено пульсаров {int(best_row['pulsars_found'])}")
print(f"SVM после PCA: тест {pca_best['test_acc_%']}%, опорных векторов {int(pca_best['n_sv'])}, "
      f"найдено пульсаров {int(pca_best['pulsars_found'])}")

# ---------------------------------------------------------------------------
# Файл с готовыми цифрами для отчёта и защиты
# ---------------------------------------------------------------------------
report_text = f"""ГОТОВЫЕ ЦИФРЫ ДЛЯ ЗАЩИТЫ ЛР4 (Вариант 4 - Пульсары, SVM + PCA)
========================================================================
Данные: {len(table)} наблюдений, {len(feature_cols)} признаков + метка '{target_col}'.
  Шум (0): {class_counts[0]} ({class_shares[0]:.2f}%), пульсары (1): {class_counts[1]} ({class_shares[1]:.2f}%).
Разбиение 6:4 (random_state={RANDOM_STATE}, stratify): train {n_train}, test {n_test} (в тесте {total_test_pulsars} пульсаров).
Глупая модель "всегда шум": {baseline:.2f}% верных ответов, 0 найденных пульсаров.

ЗАДАНИЕ 5. SVM (перебрано {len(results_df)} моделей: kernel x C x gamma x coef0 x degree)
  Минимальная ошибка на тесте R_min = {r_min:.5f} ({100 - r_min * 100:.2f}% верных), модель: kernel={best_by_acc['kernel']}, C={best_by_acc['C']}, gamma={best_by_acc['gamma']}, coef0={best_by_acc['coef0']}, degree={best_by_acc['degree']}, опорных векторов {int(best_by_acc['n_sv'])}.
  Граница (1-SE): R_min + SE = {border:.5f}. В коридор попало моделей: {int(results_df['in_1SE'].sum())}.
  ВЫБРАНА самая простая в коридоре:
    kernel = {best_row['kernel']}, C = {best_row['C']}, gamma = {best_row['gamma']}, coef0 = {best_row['coef0']}, degree = {best_row['degree']}
    опорных векторов: {int(best_row['n_sv'])} из {n_train}
    точность train = {best_row['train_acc_%']}%, test = {best_row['test_acc_%']}%, разрыв = {best_row['gap_%']}%
    найдено пульсаров: {int(best_row['pulsars_found'])} из {total_test_pulsars}; пропущено {int(best_row['pulsars_missed'])}; ложных тревог {int(best_row['false_alarms'])}
  Лучшие по ядрам (ошибка R на тесте):
{results_df.sort_values('R_test').groupby('kernel', sort=False).head(1)[['kernel','C','gamma','coef0','degree','n_sv','test_acc_%','pulsars_found']].to_string(index=False)}

ЗАДАНИЕ 6. PCA
  Дисперсия по компонентам (%): {', '.join(f'PC{k+1}={v:.2f}' for k, v in enumerate(var_ratio * 100))}
  Накопленная дисперсия >= 95% достигается на {n_var95} компонентах.
  По (1-SE)-правилу на точность выбрано n = {n_best} компонент (дисперсия {pca_best['variance_%']}%).
  До PCA:    test {best_row['test_acc_%']}%, опорных векторов {int(best_row['n_sv'])}, найдено пульсаров {int(best_row['pulsars_found'])}, ложных тревог {int(best_row['false_alarms'])}, время обучения {best_row['fit_sec']} c
  После PCA: test {pca_best['test_acc_%']}%, опорных векторов {int(pca_best['n_sv'])}, найдено пульсаров {int(pca_best['pulsars_found'])}, ложных тревог {int(pca_best['false_alarms'])}, время обучения {pca_best['fit_sec']} c

Таблица SVM по числу компонент:
{pca_df.drop(columns=['SE_R']).to_string(index=False)}
"""
with open("ГОТОВЫЕ_ЦИФРЫ_ДЛЯ_ЗАЩИТЫ_ЛР4.txt", "w", encoding="utf-8") as f:
    f.write(report_text)

# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------
# График 1: ошибка по моделям, сгруппировано по ядрам, и граница (1-SE)
fig1, ax = plt.subplots(figsize=(12, 5.5))
colors = {"linear": "#1f77b4", "rbf": "#d62728", "poly": "#2ca02c", "sigmoid": "#9467bd"}
for k, color in colors.items():
    sub = results_df[(results_df["kernel"] == k) & (results_df["pulsars_found"] > 0)]
    ax.scatter(sub["n_sv"], sub["R_test"] * 100, c=color, label=k, alpha=0.75, s=45)
ax.axhline(border * 100, color="green", linestyle="--", label=f"граница (1-SE): {border * 100:.2f}%")
ax.scatter([best_row["n_sv"]], [best_row["R_test"] * 100], s=260, facecolors="none",
           edgecolors="black", linewidths=2, label="выбранная модель")
ax.set_xlabel("Число опорных векторов (сложность модели)")
ax.set_ylabel("Ошибка на тесте R(t), %")
ax.set_title("Подбор SVM: ошибка и сложность всех моделей")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend()
fig1.tight_layout()
fig1.savefig("lab4_svm_selection.png", dpi=160)

# График 2: PCA - доли дисперсии и точность SVM по числу компонент
fig2, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(range(1, len(var_ratio) + 1), var_ratio * 100, color="#4c78a8", label="дисперсия компоненты")
axes[0].plot(range(1, len(var_ratio) + 1), cum_var * 100, marker="o", color="#d62728", label="накопленная")
axes[0].axhline(95, color="green", linestyle="--", label="95%")
axes[0].set_xlabel("Номер главной компоненты")
axes[0].set_ylabel("Доля дисперсии, %")
axes[0].set_title("Метод главных компонент: объяснённая дисперсия")
axes[0].legend()
axes[0].grid(True, linestyle=":", alpha=0.6)

axes[1].plot(pca_df["n_components"], pca_df["test_acc_%"], marker="o", color="#1f77b4", label="точность на тесте, %")
axes[1].axhline(best_row["test_acc_%"], color="gray", linestyle="--", label="без PCA (8 признаков)")
axes[1].axvline(n_best, color="green", linestyle=":", label=f"выбрано n = {n_best}")
axes[1].set_xlabel("Число главных компонент")
axes[1].set_ylabel("Точность, %")
axes[1].set_title("SVM после PCA: точность от числа компонент")
axes[1].legend()
axes[1].grid(True, linestyle=":", alpha=0.6)
fig2.tight_layout()
fig2.savefig("lab4_pca_analysis.png", dpi=160)

# График 3: тест в плоскости двух первых компонент
pca2 = decomposition.PCA(n_components=2, random_state=RANDOM_STATE).fit(Xtr)
Z2 = pca2.transform(Xte)
fig3, ax3 = plt.subplots(figsize=(8, 6))
mask0 = (yte.values == 0)
ax3.scatter(Z2[mask0, 0], Z2[mask0, 1], s=6, c="#9ecae1", label="шум (0)", alpha=0.5)
ax3.scatter(Z2[~mask0, 0], Z2[~mask0, 1], s=10, c="#d62728", label="пульсар (1)", alpha=0.8)
ax3.set_xlabel("PC1")
ax3.set_ylabel("PC2")
ax3.set_title("Тестовая выборка в плоскости двух главных компонент")
ax3.legend()
ax3.grid(True, linestyle=":", alpha=0.5)
fig3.tight_layout()
fig3.savefig("lab4_pca_scatter.png", dpi=160)

print("\nСохранены файлы в папку скрипта:")
print("  lab4_svm_results.csv, lab4_pca_results.csv")
print("  lab4_svm_selection.png, lab4_pca_analysis.png, lab4_pca_scatter.png")
print("  ГОТОВЫЕ_ЦИФРЫ_ДЛЯ_ЗАЩИТЫ_ЛР4.txt")

plt.show()
