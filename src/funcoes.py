
from pathlib import Path
import numpy as np, pandas as pd

def raiz_projeto(inicio=None):
    p=Path(inicio or Path.cwd()).resolve()
    for candidato in [p,*p.parents]:
        if (candidato/'dados').exists() and (candidato/'notebooks').exists(): return candidato
    raise FileNotFoundError('Execute dentro da pasta projeto_soft_sensor.')

def carregar_csv(caminho):
    df=pd.read_csv(caminho,encoding='utf-8-sig')
    col=None
    for nome in ['timestamp','tempo','datetime','data_hora','time']:
        if nome in df.columns:
            col=nome; break
    if col is None:
        raise KeyError(f'Arquivo sem coluna temporal conhecida: {list(df.columns[:10])}')
    ts=pd.to_datetime(df[col],errors='coerce',utc=True)
    if ts.dt.tz is None:
        ts=pd.to_datetime(df[col],errors='coerce').dt.tz_localize('UTC')
    df=df.copy()
    df['timestamp']=ts.dt.tz_convert('America/Sao_Paulo')
    return df.sort_values('timestamp').reset_index(drop=True)


def carregar_clima_open_meteo(caminho):
    df=pd.read_csv(caminho,encoding='utf-8-sig')
    df.columns=df.columns.str.lower()
    if 'ts' not in df.columns:
        raise KeyError(f'Arquivo climático sem coluna ts: {list(df.columns[:10])}')
    df=df.copy()
    if 'fonte' in df.columns:
        df=df[df['fonte'].fillna('').str.contains('open-meteo',case=False,na=False)].copy()
    ts=pd.to_datetime(df['ts'],errors='coerce')
    if ts.dt.tz is None:
        ts=ts.dt.tz_localize('America/Sao_Paulo')
    else:
        ts=ts.dt.tz_convert('America/Sao_Paulo')
    df['timestamp']=ts
    df=df.dropna(subset=['timestamp']).drop_duplicates(subset='timestamp').sort_values('timestamp').reset_index(drop=True)
    mapeamento={
        'te_c':'temperatura_ambiente_C',
        'i_wm2':'radiacao_solar_global_W_m2',
        'vv_ms':'velocidade_vento_m_s',
        'ure_pct':'umidade_relativa_ar_pct',
        'tpo_c':'temperatura_ponto_orvalho_C',
    }
    return df.rename(columns=mapeamento)[['timestamp','temperatura_ambiente_C','radiacao_solar_global_W_m2','velocidade_vento_m_s','umidade_relativa_ar_pct','temperatura_ponto_orvalho_C']]


def normalizar_csv_real(df):
    x=df.copy()
    if 'timestamp' not in x.columns:
        raise KeyError('O DataFrame real precisa conter a coluna timestamp.')
    x=x.dropna(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    mapeamento={
        'setor_127':'setor_127',
        'temperatura_128':'temperatura_interna_C',
        'umidade_relativa_129':'umidade_relativa_interna_pct',
        'tensiometria_130':'tensiometria_130',
        'ponto_orvalho_131':'ponto_orvalho_131',
        'dpv_inst_132':'dpv_inst_132',
        'radiacao_inst_133':'radiacao_inst_133',
        'radiacao_acum_134':'radiacao_acum_134',
        'rssi_d_169':'rssi_d_169',
        'rssi_u_170':'rssi_u_170',
        'umidade_relativa2_439':'umidade_relativa2_439',
        'ponto_orvalho2_440':'ponto_orvalho2_440',
        'dpv2_441':'dpv2_441',
        'radiacao1_442':'radiacao1_442',
        'radiacao2_443':'radiacao2_443',
        'co2_444':'co2_444',
        'setor_273':'setor_273',
        'radiacao_acum_274':'radiacao_acum_274',
        'radiacao_inst_275':'radiacao_inst_275',
        'chuva_hora_370':'chuva_hora_370',
        'chuva_dia_371':'chuva_dia_371',
        'chuva_semana_372':'chuva_semana_372',
    }
    x=x.rename(columns=mapeamento)
    return x


def montar_dados_sincronizados(caminho_sensor, caminho_clima, colunas_sensor=None, tolerancia='15min'):
    sensor_cols = colunas_sensor or [
        'temperatura_interna_C',
        'umidade_relativa_interna_pct',
        'ponto_orvalho_131',
        'radiacao_inst_133',
        'radiacao_acum_134',
        'rssi_d_169',
        'rssi_u_170',
        'umidade_relativa2_439',
        'ponto_orvalho2_440',
        'dpv2_441',
        'co2_444',
    ]
    clima_cols = [
        'temperatura_ambiente_C',
        'umidade_relativa_ar_pct',
        'radiacao_solar_global_W_m2',
        'temperatura_ponto_orvalho_C',
        'velocidade_vento_m_s',
    ]

    sens = normalizar_csv_real(carregar_csv(caminho_sensor)).sort_values('timestamp').reset_index(drop=True)
    clima = carregar_clima_open_meteo(caminho_clima).sort_values('timestamp').reset_index(drop=True)
    dados = pd.merge_asof(sens, clima, on='timestamp', direction='nearest', tolerance=pd.Timedelta(tolerancia))
    mask = dados[sensor_cols].notna().any(axis=1)
    dados = dados.loc[mask, sensor_cols + clima_cols + ['timestamp']].copy().reset_index(drop=True)

    dados.insert(0, 'tempo', dados['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S%z'))
    dados['tempo'] = dados['tempo'].str[:-2] + ':' + dados['tempo'].str[-2:]
    dados['status_sincronizacao'] = 'sensor+clima' if dados[clima_cols].notna().any().any() else 'sensor_sem_clima'
    return dados[['tempo'] + sensor_cols + clima_cols + ['timestamp', 'status_sincronizacao']]


def resumo_temporal(df):
    d=df['timestamp'].diff().dt.total_seconds().div(60)
    return {'linhas':len(df),'inicio':df.timestamp.min(),'fim':df.timestamp.max(),'duplicados':int(df.timestamp.duplicated().sum()),'frequencia_mediana_min':float(d.median()),'lacunas_maiores':int((d>d.median()*1.5).sum())}

def atributos_temporais(df):
    x=df.copy()
    h=x.timestamp.dt.hour+x.timestamp.dt.minute/60
    x['hora_seno']=np.sin(2*np.pi*h/24)
    x['hora_cosseno']=np.cos(2*np.pi*h/24)
    dia_ano=x.timestamp.dt.dayofyear-1+h/24
    dias_no_ano=np.where(x.timestamp.dt.is_leap_year,366.0,365.0)
    angulo_ano=2*np.pi*dia_ano/dias_no_ano
    x['dia_ano_seno']=np.sin(angulo_ano)
    x['dia_ano_cosseno']=np.cos(angulo_ano)
    if 'direcao_vento_graus' in x.columns:
        ang=np.deg2rad(x['direcao_vento_graus']); x['vento_dir_seno']=np.sin(ang); x['vento_dir_cosseno']=np.cos(ang)
    return x

MAPA_CLASSES_FALHAS = {
    'normal': 0,
    'sensor_travado_temperatura': 1,
    'ruido_excessivo_temperatura': 2,
    'falha_de_comunicacao': 3,
    'dado_faltante_aleatorio': 4,
    'valor_fisicamente_impossivel': 5,
    'pico_isolado_desconhecido': 6,
}


def criar_base_com_falhas(df, eventos_por_tipo=15, tamanho_evento=12, seed=42, sigma_ruido=1.0):
    colunas_obrigatorias = ['timestamp', 'temperatura_interna_C']
    ausentes = [coluna for coluna in colunas_obrigatorias if coluna not in df.columns]
    if ausentes:
        raise KeyError(f'Colunas obrigatorias ausentes para injetar falhas: {ausentes}')
    if 'evento_referencia' in df.columns:
        raise ValueError('A entrada deve ser a base real limpa, sem evento_referencia.')
    if eventos_por_tipo < 1 or tamanho_evento < 2 or sigma_ruido <= 0:
        raise ValueError('eventos_por_tipo, tamanho_evento e sigma_ruido devem ser positivos.')

    x = df.copy().sort_values('timestamp').reset_index(drop=True)
    if x['timestamp'].isna().any() or x['timestamp'].duplicated().any():
        raise ValueError('timestamp deve estar preenchido e ser unico na base real.')
    temperatura_limpa = pd.to_numeric(x['temperatura_interna_C'], errors='coerce')
    if temperatura_limpa.isna().any():
        raise ValueError('A temperatura interna limpa deve estar preenchida e numerica.')
    if not np.isfinite(temperatura_limpa.to_numpy(dtype=float)).all():
        raise ValueError('A temperatura interna limpa deve conter somente valores finitos.')

    n = len(x)
    fim_treino = int(n * 0.6)
    fim_validacao = int(n * 0.8)
    particao_por_indice = np.full(n, 'teste', dtype=object)
    particao_por_indice[:fim_treino] = 'treino'
    particao_por_indice[fim_treino:fim_validacao] = 'validacao'
    x['particao'] = particao_por_indice
    x['temperatura_interna_original_C'] = temperatura_limpa.astype(float)
    x['temperatura_interna_C'] = temperatura_limpa.astype(float)
    x['evento_referencia'] = 'normal'
    x['classe_alvo'] = MAPA_CLASSES_FALHAS['normal']
    x['qualidade_consolidada'] = 'valido'
    x['apto_treino_soft_sensor'] = 1
    x['flag_falha_sintetica'] = 0

    flags_por_evento = {
        'sensor_travado_temperatura': 'flag_sensor_travado_temperatura',
        'ruido_excessivo_temperatura': 'flag_ruido_excessivo_temperatura',
        'falha_de_comunicacao': 'flag_falha_comunicacao',
        'dado_faltante_aleatorio': 'flag_dado_faltante_aleatorio',
        'valor_fisicamente_impossivel': 'flag_valor_fisicamente_impossivel',
        'pico_isolado_desconhecido': 'flag_pico_isolado_desconhecido',
    }
    for flag in flags_por_evento.values():
        x[flag] = 0
    x['flag_temp_ausente'] = 0
    x['flag_ur_ausente'] = x['umidade_relativa_interna_pct'].isna().astype(int) if 'umidade_relativa_interna_pct' in x else 0
    x['flag_temp_limite_fisico'] = 0
    x['flag_ur_limite_fisico'] = 0

    classes_falha = [classe for classe in MAPA_CLASSES_FALHAS if classe != 'normal']
    rng = np.random.default_rng(seed)
    por_particao = [
        ('treino', 0, fim_treino, int(round(eventos_por_tipo * 0.6))),
        ('validacao', fim_treino, fim_validacao, int(round(eventos_por_tipo * 0.2))),
    ]
    por_particao.append(('teste', fim_validacao, n, eventos_por_tipo - por_particao[0][3] - por_particao[1][3]))
    tamanho_janela_classificador = 12
    passo_janelas = 3
    espacamento_minimo = tamanho_evento + tamanho_janela_classificador
    numero_evento_impossivel = 0

    for nome_particao, inicio, fim, eventos_nesta_particao in por_particao:
        total_eventos = eventos_nesta_particao * len(classes_falha)
        inicio_busca = inicio + tamanho_janela_classificador
        fim_busca = fim - tamanho_evento - tamanho_janela_classificador
        candidatos = np.arange(inicio_busca, fim_busca + 1)
        candidatos = candidatos[candidatos % passo_janelas == 0]
        if total_eventos == 0:
            continue
        if len(candidatos) < total_eventos:
            raise ValueError(
                f'Poucas amostras na particao {nome_particao} para posicionar '
                f'{total_eventos} eventos sem sobreposicao.'
            )
        posicoes = np.rint(np.linspace(0, len(candidatos) - 1, total_eventos + 2)[1:-1]).astype(int)
        inicios_eventos = candidatos[posicoes]
        if np.any(np.diff(inicios_eventos) < espacamento_minimo):
            raise ValueError(f'Nao foi possivel separar eventos na particao {nome_particao}.')

        tipos_evento = [classe for classe in classes_falha for _ in range(eventos_nesta_particao)]
        rng.shuffle(tipos_evento)
        for inicio_evento, classe in zip(inicios_eventos, tipos_evento):
            indices = np.arange(inicio_evento, inicio_evento + tamanho_evento)
            trecho_limpo = temperatura_limpa.iloc[indices].to_numpy(dtype=float)
            x.loc[indices, 'evento_referencia'] = classe
            x.loc[indices, 'classe_alvo'] = MAPA_CLASSES_FALHAS[classe]
            x.loc[indices, 'qualidade_consolidada'] = classe
            x.loc[indices, 'apto_treino_soft_sensor'] = 0
            x.loc[indices, 'flag_falha_sintetica'] = 1
            x.loc[indices, flags_por_evento[classe]] = 1

            if classe == 'sensor_travado_temperatura':
                x.loc[indices, 'temperatura_interna_C'] = trecho_limpo[0]
            elif classe == 'ruido_excessivo_temperatura':
                x.loc[indices, 'temperatura_interna_C'] = trecho_limpo + rng.normal(0, sigma_ruido, tamanho_evento)
            elif classe == 'falha_de_comunicacao':
                x.loc[indices, 'temperatura_interna_C'] = np.nan
            elif classe == 'dado_faltante_aleatorio':
                faltantes = rng.choice(indices, size=max(1, tamanho_evento // 4), replace=False)
                x.loc[faltantes, 'temperatura_interna_C'] = np.nan
            elif classe == 'valor_fisicamente_impossivel':
                valor_invalido = -25.0 if numero_evento_impossivel % 2 == 0 else 85.0
                numero_evento_impossivel += 1
                x.loc[indices, 'temperatura_interna_C'] = valor_invalido
            elif classe == 'pico_isolado_desconhecido':
                indice_pico = int(rng.choice(indices))
                amplitude = 10.0 if rng.integers(0, 2) else -10.0
                x.loc[indice_pico, 'temperatura_interna_C'] = trecho_limpo[indice_pico - inicio_evento] + amplitude
                x.loc[indice_pico, 'flag_pico_isolado_desconhecido'] = 1

    temperatura_injetada = x['temperatura_interna_C']
    x['flag_temp_ausente'] = temperatura_injetada.isna().astype(int)
    x['flag_temp_limite_fisico'] = (
        (temperatura_injetada < -20) | (temperatura_injetada > 80)
    ).fillna(False).astype(int)
    if 'umidade_relativa_interna_pct' in x.columns:
        ur = x['umidade_relativa_interna_pct']
        x['flag_ur_limite_fisico'] = ((ur < 0) | (ur > 100)).fillna(False).astype(int)
    x['delta_temp_abs'] = temperatura_injetada.diff().abs()
    limiar_salto = temperatura_limpa.diff().abs().quantile(0.999)
    x['flag_salto_estatistico'] = (x['delta_temp_abs'] > limiar_salto).fillna(False).astype(int)
    return x


def metricas_regressao(y,p):
    from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
    return {'MAE':mean_absolute_error(y,p),'RMSE':mean_squared_error(y,p)**0.5,'R2':r2_score(y,p),'vies_medio':float(np.mean(p-y))}

def extrair_janelas(df,col='temperatura_interna_C',janela=12,passo=3):
    rows=[]; vals=df[col].to_numpy(float); ext=df['temperatura_ambiente_C'].to_numpy(float); labels=df['classe_alvo'].to_numpy(int); times=df.timestamp.to_numpy()
    partitions=df['particao'].to_numpy() if 'particao' in df.columns else None
    for i in range(0,len(df)-janela+1,passo):
        j=i+janela
        if partitions is not None and np.any(partitions[i:j] != partitions[i]):
            continue
        x=vals[i:j]; xe=ext[i:j]; valid=np.isfinite(x); valid_values=x[valid]; counts=np.bincount(labels[i:j],minlength=len(MAPA_CLASSES_FALHAS)); cls=int(np.argmax(counts))
        dif=np.diff(x); dif=dif[valid[:-1]&valid[1:]]
        valid_ext=valid&np.isfinite(xe); pair_x=x[valid_ext]; pair_ext=xe[valid_ext]
        if len(pair_x)>1 and np.std(pair_x)>0 and np.std(pair_ext)>0:
            corr=np.corrcoef(pair_x,pair_ext)[0,1]
        else:
            corr=0.0
        missing=~valid; run=0; max_run=0
        for is_missing in missing:
            run=run+1 if is_missing else 0
            max_run=max(max_run,run)
        if len(valid_values):
            media=float(valid_values.mean()); mediana=float(np.median(valid_values)); minimo=float(valid_values.min()); maximo=float(valid_values.max())
            desvio=float(valid_values.std(ddof=1)) if len(valid_values)>1 else np.nan
            variancia=float(valid_values.var(ddof=1)) if len(valid_values)>1 else np.nan
            amplitude=float(maximo-minimo); iqr=float(np.quantile(valid_values,.75)-np.quantile(valid_values,.25))
            inclinacao=float(np.polyfit(np.flatnonzero(valid),valid_values,1)[0]) if len(valid_values)>1 else np.nan
            dif_media_externa=float(np.mean(pair_x-pair_ext)) if len(pair_x) else np.nan
            valores_unicos=int(len(np.unique(np.round(valid_values,2))))
        else:
            media=mediana=minimo=maximo=desvio=variancia=amplitude=iqr=inclinacao=dif_media_externa=np.nan
            valores_unicos=0
        evento_dominante=next(nome for nome,valor in MAPA_CLASSES_FALHAS.items() if valor==cls)
        partition=partitions[j-1] if partitions is not None else None
        rows.append({'indice_inicio':i,'indice_fim':j-1,'timestamp_inicio':times[i],'timestamp_fim':times[j-1],'media':media,'mediana':mediana,'minimo':minimo,'maximo':maximo,'desvio_padrao':desvio,'variancia':variancia,'amplitude':amplitude,'iqr':iqr,'dif_media_abs':float(np.abs(dif).mean()) if len(dif) else np.nan,'dif_max_abs':float(np.abs(dif).max()) if len(dif) else np.nan,'var_diferencas':float(dif.var(ddof=1)) if len(dif)>1 else np.nan,'prop_dif_zero':float(np.mean(np.abs(dif)<.011)) if len(dif) else np.nan,'valores_unicos':valores_unicos,'inclinacao':inclinacao,'dif_media_externa':dif_media_externa,'correlacao_externa':float(corr),'prop_faltante':float(missing.mean()),'max_seq_faltante':int(max_run),'n_validos':int(valid.sum()),'classe':cls,'evento_dominante':evento_dominante,'particao':partition})
    return pd.DataFrame(rows)
