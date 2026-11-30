# Parte C - Erro tipo II e dimensionamento de amostra

import math
from scipy import stats
from intervalos import verifica_nivel
from testes import verifica_alternativa


# valor de z do erro tipo I: z(α/2) no bilateral e z(α) no unilateral
def z_alfa(alfa, alternativa):
    if alternativa == "bilateral":
        return float(stats.norm.ppf(1 - alfa / 2))
    return float(stats.norm.ppf(1 - alfa))


# confere se o valor real está do lado que H1 diz
def verifica_lado(valor0, valor_real, alternativa):
    if valor_real == valor0:
        raise ValueError("o valor real deve ser diferente do valor de H0")
    if alternativa == "esquerda" and valor_real > valor0:
        raise ValueError("com H1 à esquerda (<), o valor real deve ser menor que o de H0")
    if alternativa == "direita" and valor_real < valor0:
        raise ValueError("com H1 à direita (>), o valor real deve ser maior que o de H0")


# ---------------------------------------------------------------
# ERRO TIPO II
# ---------------------------------------------------------------

# probabilidade do erro tipo II (β) no teste de uma média com σ conhecido
# mu0: média de H0 | mu_real: média verdadeira que queremos detectar
# segue o exemplo da aula 10: acha a região de aceitação em x̄ e calcula P(aceitar H0 | μ = mu_real)
def erro_tipo2(mu0, mu_real, desvio, n, alfa=0.05, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if n < 1:
        raise ValueError("n deve ser positivo")
    if desvio <= 0:
        raise ValueError("o desvio padrão deve ser positivo")

    erro_padrao = desvio / math.sqrt(n)
    z = z_alfa(alfa, alternativa)

    # região de aceitação de H0 (na escala de x̄)
    if alternativa == "bilateral":
        lim_inf = mu0 - z * erro_padrao
        lim_sup = mu0 + z * erro_padrao
    elif alternativa == "direita":
        lim_inf = -math.inf
        lim_sup = mu0 + z * erro_padrao
    else:
        lim_inf = mu0 - z * erro_padrao
        lim_sup = math.inf

    # β = P(lim_inf <= x̄ <= lim_sup) quando a média verdadeira é mu_real
    z_inf = (lim_inf - mu_real) / erro_padrao
    z_sup = (lim_sup - mu_real) / erro_padrao
    beta = float(stats.norm.cdf(z_sup)) - float(stats.norm.cdf(z_inf))

    return {
        "h0": f"μ = {mu0}",
        "media_real": mu_real,
        "regiao_aceitacao": (lim_inf, lim_sup),
        "z_padronizado": (z_inf, z_sup),
        "beta": beta,
        "poder": 1 - beta,
    }


# ---------------------------------------------------------------
# TAMANHO DE AMOSTRA PARA TESTES (α e β) - tabela da aula 10
# ---------------------------------------------------------------

# média: com σ conhecido usa Z
# sem σ: usa S de uma amostra piloto de tamanho n_piloto e a t com gl = n_piloto - 1
def tamanho_amostra_media(mu0, mu_real, alfa, beta, alternativa="bilateral",
                          desvio_pop=None, desvio_amostral=None, n_piloto=None):
    verifica_nivel(alfa)
    verifica_nivel(beta)
    verifica_alternativa(alternativa)
    verifica_lado(mu0, mu_real, alternativa)

    delta = abs(mu_real - mu0)

    if desvio_pop is not None:
        if desvio_pop <= 0:
            raise ValueError("o desvio padrão deve ser positivo")
        desvio = desvio_pop
        valor_alfa = z_alfa(alfa, alternativa)
        valor_beta = float(stats.norm.ppf(1 - beta))
        distribuicao = "Z"
    elif desvio_amostral is not None and n_piloto is not None:
        if desvio_amostral <= 0 or n_piloto < 2:
            raise ValueError("desvio amostral deve ser positivo e n_piloto >= 2")
        desvio = desvio_amostral
        gl = n_piloto - 1
        if alternativa == "bilateral":
            valor_alfa = float(stats.t.ppf(1 - alfa / 2, gl))
        else:
            valor_alfa = float(stats.t.ppf(1 - alfa, gl))
        valor_beta = float(stats.t.ppf(1 - beta, gl))
        distribuicao = f"t (gl = {gl}, da amostra piloto)"
    else:
        raise ValueError("informe desvio_pop, ou desvio_amostral junto com n_piloto")

    n_calculado = ((valor_alfa + valor_beta) * desvio / delta) ** 2
    n = math.ceil(n_calculado)

    resultado = {
        "distribuicao": distribuicao,
        "d": delta / desvio,
        "n_calculado": n_calculado,
        "n": n,
    }
    if n_piloto is not None and desvio_pop is None:
        resultado["faltam_coletar"] = max(0, n - n_piloto)
    return resultado


# proporção: H0: p = p0, e queremos detectar p = p_real
def tamanho_amostra_proporcao(p0, p_real, alfa, beta, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_nivel(beta)
    verifica_alternativa(alternativa)
    if p0 <= 0 or p0 >= 1 or p_real <= 0 or p_real >= 1:
        raise ValueError("p0 e p_real devem estar entre 0 e 1")
    verifica_lado(p0, p_real, alternativa)

    z_a = z_alfa(alfa, alternativa)
    z_b = float(stats.norm.ppf(1 - beta))
    delta = abs(p_real - p0)

    n_calculado = ((z_a * math.sqrt(p0 * (1 - p0)) + z_b * math.sqrt(p_real * (1 - p_real))) / delta) ** 2

    return {
        "distribuicao": "Z (binomial aproximada pela normal)",
        "n_calculado": n_calculado,
        "n": math.ceil(n_calculado),
    }


# variância: H0: σ² = variancia0, e queremos detectar σ² = variancia_real
# aproximação de Guenther e Thomas (1965), referência [3] da aula 10:
#   n = 1/2 * ((z_alfa + z_beta) / ln(σ/σ0))² + 1
# obs: no slide aparece ln(F) com F = σ²/σ0², mas a fórmula só bate com o cálculo
# exato pela qui-quadrado usando a razão dos DESVIOS (σ/σ0). ver validacao.py
def tamanho_amostra_variancia(variancia0, variancia_real, alfa, beta, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_nivel(beta)
    verifica_alternativa(alternativa)
    if variancia0 <= 0 or variancia_real <= 0:
        raise ValueError("as variâncias devem ser positivas")
    verifica_lado(variancia0, variancia_real, alternativa)

    z_a = z_alfa(alfa, alternativa)
    z_b = float(stats.norm.ppf(1 - beta))
    razao_desvios = math.sqrt(variancia_real / variancia0)

    n_calculado = 0.5 * ((z_a + z_b) / math.log(razao_desvios)) ** 2 + 1

    return {
        "distribuicao": "Qui-quadrado (aproximação de Guenther)",
        "razao_variancias": variancia_real / variancia0,
        "n_calculado": n_calculado,
        "n": math.ceil(n_calculado),
    }


# ---------------------------------------------------------------
# TAMANHO DE AMOSTRA PARA INTERVALO DE CONFIANÇA (erro máximo E0) - aula 08
# ---------------------------------------------------------------

# média: n = (z . σ / E0)²  ou  n = (t . S / E0)² com S e gl da amostra piloto
def tamanho_amostra_ic_media(erro_max, nivel_confianca, desvio_pop=None,
                             desvio_amostral=None, n_piloto=None):
    verifica_nivel(nivel_confianca)
    if erro_max <= 0:
        raise ValueError("o erro máximo deve ser positivo")

    alfa = 1 - nivel_confianca

    if desvio_pop is not None:
        desvio = desvio_pop
        valor_critico = float(stats.norm.ppf(1 - alfa / 2))
        distribuicao = "Z"
    elif desvio_amostral is not None and n_piloto is not None:
        if n_piloto < 2:
            raise ValueError("a amostra piloto precisa ter pelo menos 2 elementos")
        desvio = desvio_amostral
        valor_critico = float(stats.t.ppf(1 - alfa / 2, n_piloto - 1))
        distribuicao = f"t (gl = {n_piloto - 1}, da amostra piloto)"
    else:
        raise ValueError("informe desvio_pop, ou desvio_amostral junto com n_piloto")

    if desvio <= 0:
        raise ValueError("o desvio padrão deve ser positivo")

    n_calculado = (valor_critico * desvio / erro_max) ** 2
    n = math.ceil(n_calculado)

    resultado = {
        "distribuicao": distribuicao,
        "valor_critico": valor_critico,
        "n_calculado": n_calculado,
        "n": n,
    }
    if n_piloto is not None and desvio_pop is None:
        resultado["faltam_coletar"] = max(0, n - n_piloto)
    return resultado


# proporção: n = z² . p(1-p) / E0²
# se não tiver estimativa de p, usa 0.5 (é o pior caso, dá o maior n)
def tamanho_amostra_ic_proporcao(erro_max, nivel_confianca, p_estimado=None):
    verifica_nivel(nivel_confianca)
    if erro_max <= 0 or erro_max >= 1:
        raise ValueError("o erro máximo deve estar entre 0 e 1")

    if p_estimado is None:
        p_estimado = 0.5
    if p_estimado <= 0 or p_estimado >= 1:
        raise ValueError("p_estimado deve estar entre 0 e 1")

    alfa = 1 - nivel_confianca
    z = float(stats.norm.ppf(1 - alfa / 2))
    n_calculado = z ** 2 * p_estimado * (1 - p_estimado) / erro_max ** 2

    return {
        "distribuicao": "Z",
        "p_usado": p_estimado,
        "n_calculado": n_calculado,
        "n": math.ceil(n_calculado),
    }
