# forma fácil de hacer los códigos: 
# hacer cada ejercicio dentro de cada if
# si solo queréis ejecutar vuestro ejercicio, poner solo el número del ejercicio en la lista esta
# si no ignorar esto
import math
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from statsmodels.stats.power import TTestPower

df_cv = pd.read_csv('cv_folds_spam.csv')
predicciones = pd.read_csv("predicciones_test_spam.csv")

ejercicios = [1,3,4,5,6]

if 1 in ejercicios:
    print('====EJERCICIO 1====')

if 2 in ejercicios:
    print('====EJERCICIO 2====')

    # ==============================================================================
    # 1. CARGA DE DATOS Y ANÁLISIS EXPLORATORIO (cv_folds_spam.csv)
    # ==============================================================================
    df_cv['diff'] = df_cv['accuracy_modelo_b'] - df_cv['accuracy_modelo_a']
    df_cv['diff_pp'] = df_cv['diff'] * 100

    n = len(df_cv)
    df_gl = n - 1  # Grados de libertad (n - 1 = 9)
    folds_positivos = int((df_cv['diff'] > 0).sum())

    cols_num = ['accuracy_modelo_a', 'accuracy_modelo_b', 'diff', 'diff_pp']
    resumen = pd.DataFrame({
        'fold': ['Media', 'Mediana', 'Desv. típica (s)'],
        **{c: [df_cv[c].mean(), df_cv[c].median(), df_cv[c].std(ddof=1)] for c in cols_num}
    })
    tabla_completa = pd.concat([df_cv.astype({'fold': str}), resumen], ignore_index=True)

    print("=== 1. TABLA FOLD A FOLD (CON MEDIA, MEDIANA Y DESV. TÍPICA) ===")
    print(tabla_completa.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nFolds donde Modelo B > Modelo A: {folds_positivos}/{n}")

    print("\n=== 2. ESTADÍSTICOS DESCRIPTIVOS ADICIONALES Y CONTEXTO ===")
    for col in ['accuracy_modelo_a', 'accuracy_modelo_b', 'diff']:
        s = df_cv[col]
        iqr = s.quantile(0.75) - s.quantile(0.25)
        print(f"{col:18s} | min={s.min():.4f} | max={s.max():.4f} | IQR={iqr:.4f}")

    # Tasa de error media y reducción relativa del error
    err_a = 1 - df_cv['accuracy_modelo_a'].mean()
    err_b = 1 - df_cv['accuracy_modelo_b'].mean()
    red_rel_error = (err_a - err_b) / err_a * 100
    print(f"\nTasa de error media A      : {err_a*100:.2f}%")
    print(f"Tasa de error media B      : {err_b*100:.2f}%")
    print(f"Reducción relativa error   : {red_rel_error:.2f}%")

    # Correlación entre modelos a través de los folds
    r_ab, p_ab = stats.pearsonr(df_cv['accuracy_modelo_a'], df_cv['accuracy_modelo_b'])
    factor_corr = 1 / math.sqrt(2 * (1 - r_ab))
    print(f"\nCorrelación Pearson A vs B : r = {r_ab:.4f}, p = {p_ab:.6f}")
    print(f"Factor aprox. 1/sqrt(2(1-r)): {factor_corr:.2f}")

    # Contexto del Ejercicio 1 (normalidad y contraste no paramétrico)
    sw_stat, sw_p = stats.shapiro(df_cv['diff'])
    w_stat, w_p = stats.wilcoxon(df_cv['diff'])
    print(f"\nShapiro-Wilk (diff)        : W = {sw_stat:.4f}, p = {sw_p:.4f}")
    print(f"Wilcoxon (diff)            : W = {w_stat:.4f}, p = {w_p:.6f}")

    # ==============================================================================
    # 2. APARTADO 2a: d DE COHEN PARA MUESTRAS PAREADAS (d_z) Y MÉTRICAS ASOCIADAS
    # ==============================================================================
    mean_diff = df_cv['diff'].mean()
    std_diff = df_cv['diff'].std(ddof=1)
    se_diff = std_diff / np.sqrt(n)

    # d de Cohen pareada (d_z)
    d_cohen = mean_diff / std_diff

    # Corrección exacta de Hedges (g_z) para muestra pequeña
    J = math.gamma(df_gl / 2) / (math.sqrt(df_gl / 2) * math.gamma((df_gl - 1) / 2))
    hedges_g = d_cohen * J

    # Referencia d_av (estandarizada con desviación típica agrupada)
    std_a = df_cv['accuracy_modelo_a'].std(ddof=1)
    std_b = df_cv['accuracy_modelo_b'].std(ddof=1)
    s_pooled = math.sqrt((std_a**2 + std_b**2) / 2)
    d_av = mean_diff / s_pooled

    # Contraste t pareado e IC 95% de la diferencia media
    t_stat, p_val = stats.ttest_rel(df_cv['accuracy_modelo_b'], df_cv['accuracy_modelo_a'])
    ci_diff_low, ci_diff_high = stats.t.interval(0.95, df=df_gl, loc=mean_diff, scale=se_diff)

    # IC 95% exacto para d_z mediante distribución t no central
    ncp_low = brentq(lambda nc: stats.nct.cdf(t_stat, df_gl, nc) - 0.975, -20, 30)
    ncp_high = brentq(lambda nc: stats.nct.cdf(t_stat, df_gl, nc) - 0.025, -20, 30)
    d_ci_low, d_ci_high = ncp_low / np.sqrt(n), ncp_high / np.sqrt(n)

    print("\n=== 3. APARTADO 2a: TAMAÑO DEL EFECTO (d DE COHEN PAREADA) ===")
    print(f"n (folds)                  : {n} (gl = {df_gl})")
    print(f"Media diferencias (diff)   : {mean_diff:.6f} ({mean_diff*100:.2f} pp)")
    print(f"Desv. típica (s_diff)      : {std_diff:.6f} ({std_diff*100:.2f} pp)")
    print(f"Error estándar (SE_diff)   : {se_diff:.6f}")
    print(f"IC 95% diferencia media    : [{ci_diff_low:.6f}, {ci_diff_high:.6f}]")
    print(f"t pareado (gl={df_gl})           : t = {t_stat:.4f}, p = {p_val:.6f}")
    print(f"d de Cohen (d_z)           : {d_cohen:.4f}")
    print(f"IC 95% exacto de d_z       : [{d_ci_low:.4f}, {d_ci_high:.4f}]")
    print(f"Factor J de Hedges (gl={df_gl})  : {J:.4f}")
    print(f"g de Hedges (g_z)          : {hedges_g:.4f}")
    print(f"s_pooled (A y B)           : {s_pooled:.6f}")
    print(f"d_av (referencia marginal) : {d_av:.4f}")

    # ==============================================================================
    # 3. APARTADO 2b: ANÁLISIS DE POTENCIA Y TAMAÑO MUESTRAL
    # ==============================================================================
    power_analysis = TTestPower()

    # Escenario estándar: bilateral, alpha = 0.05, potencia = 0.80
    n_exact_80 = power_analysis.solve_power(
        effect_size=d_cohen, alpha=0.05, power=0.80, alternative='two-sided'
    )
    n_req_80 = math.ceil(n_exact_80)
    potencia_real_80 = power_analysis.power(
        effect_size=d_cohen, nobs=n_req_80, alpha=0.05, alternative='two-sided'
    )

    # Referencias adicionales: unilateral y aproximación normal
    n_unilateral = power_analysis.solve_power(
        effect_size=d_cohen, alpha=0.05, power=0.80, alternative='larger'
    )
    z_alpha = stats.norm.ppf(1 - 0.05 / 2)
    z_beta = stats.norm.ppf(0.80)
    n_norm_approx = ((z_alpha + z_beta) / d_cohen) ** 2
    t_crit_gl2 = stats.t.ppf(1 - 0.05 / 2, df=2)

    # Potencia post-hoc con n = 10
    potencia_n10 = power_analysis.power(
        effect_size=d_cohen, nobs=n, alpha=0.05, alternative='two-sided'
    )

    # Tabla de escenarios (alpha y potencia objetivo)
    escenarios = []
    for alpha in [0.05, 0.01]:
        for target_power in [0.80, 0.90, 0.95]:
            n_ex = power_analysis.solve_power(
                effect_size=d_cohen, alpha=alpha, power=target_power, alternative='two-sided'
            )
            n_c = math.ceil(n_ex)
            p_real = power_analysis.power(
                effect_size=d_cohen, nobs=n_c, alpha=alpha, alternative='two-sided'
            )
            escenarios.append((alpha, target_power, n_ex, n_c, p_real))

    df_escenarios = pd.DataFrame(
        escenarios,
        columns=['alpha', 'potencia_objetivo', 'n_continuo', 'n_entero', 'potencia_real']
    )

    # Análisis de sensibilidad (bilateral, alpha=0.05, potencia=0.80)
    sensibilidad = []
    for etiqueta, d_val in [
        ('Límite inferior IC 95% de d_z', d_ci_low),
        ('g de Hedges (g_z)', hedges_g),
        ('d de Cohen observada (d_z)', d_cohen),
        ('Límite superior IC 95% de d_z', d_ci_high),
    ]:
        n_ex = power_analysis.solve_power(
            effect_size=d_val, alpha=0.05, power=0.80, alternative='two-sided'
        )
        sensibilidad.append((etiqueta, d_val, n_ex, math.ceil(n_ex)))

    df_sensibilidad = pd.DataFrame(
        sensibilidad, columns=['escenario', 'd_supuesto', 'n_continuo', 'n_entero']
    )

    print("\n=== 4. APARTADO 2b: TAMAÑO MUESTRAL (DIFERENCIAS PAREADAS INDEPENDIENTES) ===")
    print(f"Estándar (bilateral, alpha=0.05, pot=0.80): n_cont={n_exact_80:.4f} -> n={n_req_80} (pot_real={potencia_real_80:.4f})")
    print(f"Unilateral (alpha=0.05, pot=0.80)         : n_cont={n_unilateral:.4f} -> n={math.ceil(n_unilateral)}")
    print(f"Aprox. normal (bilateral, 0.05, 0.80)     : n_cont={n_norm_approx:.4f} -> n={math.ceil(n_norm_approx)} (t_crit gl=2: {t_crit_gl2:.3f})")
    print(f"Potencia post-hoc con n=10 (alpha=0.05)   : {potencia_n10:.6f} ({potencia_n10*100:.2f}%)")

    print("\nTabla de escenarios (d_z observado):")
    print(df_escenarios.to_string(index=False))

    print("\nAnálisis de sensibilidad (bilateral, alpha=0.05, potencia=0.80):")
    print(df_sensibilidad.to_string(index=False))

    

    # ==============================================================================
    # 4. SOLAPAMIENTO DE ENTRENAMIENTO EN VALIDACIÓN CRUZADA k-FOLD
    # ==============================================================================
    print("\n=== 5. SOLAPAMIENTO DE ENTRENAMIENTO EN k-FOLD CV: (k - 2) / (k - 1) ===")
    for k in [5, 10, 30]:
        solapamiento = (k - 2) / (k - 1) * 100
        print(f"k = {k:2d} folds -> solapamiento entre cualquier par de entrenamientos: {solapamiento:.2f}%")

if 3 in ejercicios:
    print('====EJERCICIO 3====')

    # 3(a)

    tabla = pd.crosstab(
        predicciones["modelo_a_correcto"],
        predicciones["modelo_b_correcto"],
    ).reindex(index=[1, 0], columns=[1, 0], fill_value=0)

    print(tabla)

    # 3(b)
    from math import erfc, sqrt

    solo_a = tabla.loc[1, 0]
    solo_b = tabla.loc[0, 1]

    estadistico = (abs(solo_a - solo_b) - 1) ** 2 / (solo_a + solo_b)
    p_valor = erfc(sqrt(estadistico / 2))

    print(f"Estadístico de McNemar: {estadistico:.3f}")
    print(f"p-valor: {p_valor:.4f}")
    
if 4 in ejercicios:
    print('====EJERCICIO 4====')
    

import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("predicciones_test_spam.csv")
a = df["modelo_a_correcto"].to_numpy()
b = df["modelo_b_correcto"].to_numpy()
n = len(df)

# ---------------------------------------------------------------
# (a) Accuracy global y contraste de dos proporciones independientes
# ---------------------------------------------------------------
x_a, x_b = a.sum(), b.sum()
p_a, p_b = x_a / n, x_b / n
print(f"Accuracy A: {x_a}/{n} = {p_a:.4f}")
print(f"Accuracy B: {x_b}/{n} = {p_b:.4f}")
print(f"Diferencia B - A: {p_b - p_a:.4f}")

# H0: p_A = p_B   frente a   H1: p_A != p_B
# Proporción combinada bajo H0
p_pool = (x_a + x_b) / (2 * n)
se_indep = np.sqrt(p_pool * (1 - p_pool) * (1 / n + 1 / n))
z = (p_b - p_a) / se_indep
p_indep = 2 * stats.norm.sf(abs(z))
print("\n--- Contraste de dos proporciones independientes (Z) ---")
print(f"Proporción combinada: {p_pool:.4f}")
print(f"Error estándar (independientes): {se_indep:.5f}")
print(f"Z = {z:.4f}   p-valor = {p_indep:.4f}")

# Versión equivalente con chi-cuadrado sobre la tabla 2x2 modelo x acierto
tabla_indep = np.array([[x_a, n - x_a],
                        [x_b, n - x_b]])
chi2_sin, p_chi_sin, _, _ = stats.chi2_contingency(tabla_indep, correction=False)
chi2_yates, p_chi_yates, _, _ = stats.chi2_contingency(tabla_indep, correction=True)
print(f"Chi2 sin corrección = {chi2_sin:.4f} (= Z^2)   p-valor = {p_chi_sin:.4f}")
print(f"Chi2 con corrección de Yates = {chi2_yates:.4f}   p-valor = {p_chi_yates:.4f}")

# ---------------------------------------------------------------
# (b) Comparación con McNemar (con corrección de continuidad)
# ---------------------------------------------------------------
n11 = int(((a == 1) & (b == 1)).sum())   # ambos aciertan
n10 = int(((a == 1) & (b == 0)).sum())   # solo A acierta
n01 = int(((a == 0) & (b == 1)).sum())   # solo B acierta
n00 = int(((a == 0) & (b == 0)).sum())   # ambos fallan
print("\n--- Tabla pareada ---")
print(f"Ambos aciertan: {n11}  Solo A: {n10}  Solo B: {n01}  Ambos fallan: {n00}")

chi2_mc = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
p_mc = stats.chi2.sf(chi2_mc, df=1)
p_mc_exacto = stats.binomtest(n01, n01 + n10, 0.5).pvalue
print(f"McNemar chi2 = {chi2_mc:.4f}   p-valor = {p_mc:.4f}")
print(f"McNemar exacto (binomial) p-valor = {p_mc_exacto:.4f}")

print("\n--- Comparación de p-valores ---")
print(f"Proporciones independientes: {p_indep:.4f}")
print(f"McNemar:                     {p_mc:.4f}")
print(f"Más conservador: {'proporciones independientes' if p_indep > p_mc else 'McNemar'}")

# ---------------------------------------------------------------
# Qué información se pierde: correlación entre aciertos y varianza
# ---------------------------------------------------------------
# Error estándar correcto de la diferencia de proporciones pareadas
se_pareado = np.sqrt((n01 + n10) - (n01 - n10) ** 2 / n) / n
z_pareado = (p_b - p_a) / se_pareado
phi = np.corrcoef(a, b)[0, 1]
print("\n--- Información que ignora el enfoque independiente ---")
print(f"Concordantes (ambos bien + ambos mal): {n11 + n00} de {n} "
      f"({(n11 + n00) / n:.1%})")
print(f"Discordantes: {n01 + n10} ({(n01 + n10) / n:.1%})")
print(f"Correlación (phi) entre aciertos de A y B: {phi:.4f}")
print(f"Error estándar pareado de la diferencia: {se_pareado:.5f}")
print(f"Error estándar suponiendo independencia: {se_indep:.5f}")
print(f"Cociente SE_indep / SE_pareado: {se_indep / se_pareado:.3f}")
print(f"Z pareado (Wald, sin corrección) = {z_pareado:.4f}   "
      f"p-valor = {2 * stats.norm.sf(abs(z_pareado)):.4f}")

if 5 in ejercicios:
    print('====EJERCICIO 5====')
    
    # 3 a). Cálculo del odds ratio de discordancia

    odds_ratio = tabla[1][0]/tabla[0][1]

    print(f"OR (odds ratio de discordancia): {odds_ratio:.4f}")

if 6 in ejercicios:
    print('====EJERCICIO 6====')
    # 6(a)
    import pandas as pd
    from scipy.stats import levene

    latencias = pd.read_csv("latencia_inferencia_spam.csv")
    latencia_a = latencias.loc[latencias["modelo"] == "A", "latencia_ms"]
    latencia_b = latencias.loc[latencias["modelo"] == "B", "latencia_ms"]

    estadistico, p_valor = levene(latencia_a, latencia_b, center="median")

    print(f"Desviación típica de A: {latencia_a.std():.3f} ms")
    print(f"Desviación típica de B: {latencia_b.std():.3f} ms")
    print(f"Estadístico de Levene: {estadistico:.3f}")
    print(f"p-valor: {p_valor:.4g}")

    # 6(b)
    from scipy.stats import ttest_ind

    t_welch, p_welch = ttest_ind(latencia_a, latencia_b, equal_var=False)

    print(f"Media de A: {latencia_a.mean():.3f} ms")
    print(f"Media de B: {latencia_b.mean():.3f} ms")
    print(f"Estadístico de Welch: {t_welch:.3f}")
    print(f"p-valor de Welch: {p_welch:.4f}")

    # 6(c)
    import numpy as np

    rng = np.random.default_rng(42)
    repeticiones = 10_000

    p95_a = np.percentile(latencia_a, 95)
    p95_b = np.percentile(latencia_b, 95)

    muestras_a = rng.choice(
        latencia_a, size=(repeticiones, len(latencia_a)), replace=True
    )
    muestras_b = rng.choice(
        latencia_b, size=(repeticiones, len(latencia_b)), replace=True
    )

    diferencias = (
        np.percentile(muestras_b, 95, axis=1)
        - np.percentile(muestras_a, 95, axis=1)
    )
    inferior, superior = np.percentile(diferencias, [2.5, 97.5])

    print(f"P95 de A: {p95_a:.3f} ms")
    print(f"P95 de B: {p95_b:.3f} ms")
    print(f"Diferencia de P95 (B - A): {p95_b - p95_a:.3f} ms")
    print(f"IC bootstrap del 95 %: [{inferior:.3f}, {superior:.3f}] ms")
    # 6(d)
    n_a = len(latencia_a)
    n_b = len(latencia_b)

    var_combinada = (
        (n_a - 1) * latencia_a.var() + (n_b - 1) * latencia_b.var()
    ) / (n_a + n_b - 2)

    diferencia_medias = latencia_b.mean() - latencia_a.mean()
    d_cohen = diferencia_medias / np.sqrt(var_combinada)

    print(f"d de Cohen (B - A): {d_cohen:.4f}")
