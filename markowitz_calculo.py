import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# === CONFIGURACIÓN DE LA APP ===
st.set_page_config(page_title="Modelo de Portafolio de Markowitz", layout="wide")
st.title("Portafolio de Markowitz")
st.write("Sube un archivo con precios históricos.")

# === SUBIR ARCHIVO ===
archivo = st.file_uploader("Sube tu archivo (.xlsx o .csv):", type=["xlsx", "csv"])

if archivo is not None:
    # === LECTURA DE DATOS ===
    try:
        if archivo.name.endswith('.csv'):
            df = pd.read_csv(archivo, index_col=0, decimal=',', parse_dates=True)
        else:
            df = pd.read_excel(archivo, index_col=0, decimal=',', parse_dates=True)

        df.index = pd.to_datetime(df.index, dayfirst=True)

        st.subheader("Datos cargados")
        st.dataframe(df)
        st.line_chart(df)

    except Exception as e:
        st.error(f"Error al leer el archivo: {e}")
        st.stop()

    # === CÁLCULO DE RENDIMIENTOS ===
    rendimientos = df.pct_change().dropna()
    st.subheader("Rendimientos mensuales (%)")
    st.dataframe(rendimientos * 100)

    # === ESTADÍSTICAS ===
    medias = rendimientos.mean()
    varianzas = rendimientos.var()
    desvios = rendimientos.std()
    covarianzas = rendimientos.cov()

    st.subheader("Estadísticas de los activos")
    resumen = pd.DataFrame({
        'Retorno esperado': medias,
        'Varianza': varianzas,
        'Desviación estándar (riesgo)': desvios
    })
    st.dataframe(resumen)

    st.subheader("Matriz de Covarianza")
    st.dataframe(covarianzas)

    # === FUNCIONES DE PORTAFOLIO ===
    n = len(medias)
    w0 = np.repeat(1/n, n)
    cons = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    bounds = tuple((0, 1) for _ in range(n))

    def stats_portafolio(w):
        Rp = np.dot(w, medias)
        riesgo = np.sqrt(np.dot(w.T, np.dot(covarianzas, w)))
        return Rp, riesgo

    def min_varianza(w):
        return stats_portafolio(w)[1]  # minimizar el riesgo

    # === OPTIMIZACIÓN: MÍNIMA VARIANZA ===
    opt = minimize(min_varianza, w0, method='SLSQP', bounds=bounds, constraints=cons)
    w_opt = opt.x
    Rp_opt, riesgo_opt = stats_portafolio(w_opt)

    st.subheader("Portafolio de mínima varianza")
    df_opt = pd.DataFrame({'Peso óptimo': w_opt}, index=medias.index)
    st.dataframe(df_opt.T)
    st.write(f"**Retorno esperado:** {Rp_opt*100:.2f}%")
    st.write(f"**Riesgo (desv. estándar):** {riesgo_opt*100:.2f}%")

    # === FRONTERA EFICIENTE ===
    st.subheader("Frontera eficiente")

    retornos = []
    riesgos = []
    pesos = []

    for i in range(100):
        w = np.random.dirichlet(np.ones(n), size=1)[0]
        Rp, riesgo = stats_portafolio(w)
        retornos.append(Rp)
        riesgos.append(riesgo)
        pesos.append(w)

    retornos = np.array(retornos)
    riesgos = np.array(riesgos)

    fig, ax = plt.subplots()
    ax.scatter(riesgos * 100, retornos * 100, c=retornos/riesgos, cmap='viridis', s=30)
    ax.scatter(riesgo_opt * 100, Rp_opt * 100, c='red', marker='*', s=200, label='Mínima Varianza')
    ax.set_xlabel('Riesgo (%)')
    ax.set_ylabel('Retorno esperado (%)')
    ax.set_title('Frontera Eficiente')
    ax.legend()
    st.pyplot(fig)

    # === TABLA DE PORTAFOLIOS ALEATORIOS ===
    st.subheader("Conjunto factible (combinaciones)")
    tabla = pd.DataFrame(pesos, columns=medias.index)
    tabla['Retorno (%)'] = retornos * 100
    tabla['Riesgo (%)'] = riesgos * 100
    st.dataframe(tabla)

    # === DESCARGA OPCIONAL ===
    st.download_button(
        label="Descargar tabla de portafolios (CSV)",
        data=tabla.to_csv(index=False).encode('utf-8'),
        file_name='portafolios_markowitz.csv',
        mime='text/csv'
    )

else:
    st.info("Sube un archivo para comenzar el análisis.")