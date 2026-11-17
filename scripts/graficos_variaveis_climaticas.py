from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ARQUIVO = ROOT / "dados" / "02_intermediarios" / "dados_sincronizados.csv"
PASTA_SAIDA = ROOT / "resultados" / "figuras" / "series_temporais_clima"

VARIAVEIS = {
    "temperatura_ambiente_C": ("Temperatura do ar", "°C"),
    "radiacao_solar_global_W_m2": ("Radiação solar", "W/m²"),
    "velocidade_vento_m_s": ("Velocidade do vento", "m/s"),
    "umidade_relativa_ar_pct": ("Umidade relativa do ar", "%"),
    "temperatura_ponto_orvalho_C": ("Temperatura do ponto de orvalho", "°C"),
}


def main():
    if not ARQUIVO.exists():
        raise FileNotFoundError(f"Arquivo climático não encontrado: {ARQUIVO}")

    dados = pd.read_csv(ARQUIVO, encoding="utf-8-sig")
    colunas_obrigatorias = {"timestamp", *VARIAVEIS}
    faltantes = colunas_obrigatorias.difference(dados.columns)
    if faltantes:
        raise KeyError(f"Colunas obrigatórias ausentes na base sincronizada: {sorted(faltantes)}")

    dados["timestamp"] = pd.to_datetime(dados["timestamp"], errors="coerce", utc=True)
    dados = dados.dropna(subset=["timestamp"]).sort_values("timestamp")
    if dados.empty:
        raise ValueError("A base sincronizada não contém timestamps válidos.")
    dados["timestamp"] = dados["timestamp"].dt.tz_convert("America/Sao_Paulo")

    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    for coluna, (rotulo, unidade) in VARIAVEIS.items():
        valores = pd.to_numeric(dados[coluna], errors="coerce")
        figura, eixo = plt.subplots(figsize=(11.7, 8.3))
        eixo.plot(dados["timestamp"], valores, linewidth=0.9, color="#176B87")
        eixo.set_title(
            f"{rotulo} ({coluna})\n"
            f"Registros climáticos: {valores.notna().sum():,} | "
            f"ausentes: {valores.isna().mean():.1%}"
        )
        eixo.set_xlabel("Data e hora")
        eixo.set_ylabel(unidade)
        eixo.grid(True, alpha=0.3)
        eixo.xaxis.set_major_locator(mdates.AutoDateLocator())
        eixo.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(eixo.xaxis.get_major_locator())
        )
        figura.autofmt_xdate()
        figura.tight_layout()
        figura.savefig(
            PASTA_SAIDA / f"{coluna}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figura)

    print(f"Registros climáticos plotados: {len(dados):,}")
    print(f"Variáveis plotadas: {len(VARIAVEIS)}")
    print(f"Gráficos individuais: {PASTA_SAIDA}")


if __name__ == "__main__":
    main()
