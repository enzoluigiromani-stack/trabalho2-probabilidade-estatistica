# Parte A - Intervalos de confiança (média, proporção e variância)

import math
from scipy import stats


# confere se o nível de confiança é um valor entre 0 e 1 (ex: 0.95)
def verifica_nivel(nivel):
    if nivel <= 0 or nivel >= 1:
        raise ValueError("o nível deve estar entre 0 e 1 (ex: 0.95)")


# calcula n, média, desvio padrão e variância de uma lista de dados
def resumo_amostra(dados):
    n = len(dados)
    if n < 2:
        raise ValueError("a amostra precisa ter pelo menos 2 valores")

    media = sum(dados) / n

    soma_quadrados = 0
    for x in dados:
        soma_quadrados += (x - media) ** 2

    variancia = soma_quadrados / (n - 1)
    desvio = math.sqrt(variancia)

    return {"n": n, "media": media, "desvio": desvio, "variancia": variancia}


# fator de correção para população finita, usado quando N < 20n
def fator_correcao(n, N):
    if N is None or N >= 20 * n:
        return 1
    if N <= n:
        raise ValueError("o tamanho da população N deve ser maior que n")
    return math.sqrt((N - n) / (N - 1))


# IC para a média
# desvio_pop: desvio padrão da população (se conhecido)
# desvio_amostral: desvio padrão da amostra (S), usado quando σ é desconhecido
# N: tamanho da população (opcional, só para população finita)
def ic_media(n, media, nivel_confianca, desvio_pop=None, desvio_amostral=None, N=None):
    verifica_nivel(nivel_confianca)
    if n < 2:
        raise ValueError("n deve ser pelo menos 2")
    if desvio_pop is None and desvio_amostral is None:
        raise ValueError("informe desvio_pop ou desvio_amostral")

    alfa = 1 - nivel_confianca

    # escolha da distribuição (regra da aula 07)
    if desvio_pop is not None:
        distribuicao = "Z"
        motivo = "variância populacional conhecida"
        desvio = desvio_pop
        valor_critico = float(stats.norm.ppf(1 - alfa / 2))
    elif n > 30:
        distribuicao = "Z"
        motivo = "variância desconhecida, mas n > 30: usa S no lugar de σ"
        desvio = desvio_amostral
        valor_critico = float(stats.norm.ppf(1 - alfa / 2))
    else:
        distribuicao = "t"
        motivo = f"variância desconhecida e n <= 30, gl = {n - 1}"
        desvio = desvio_amostral
        valor_critico = float(stats.t.ppf(1 - alfa / 2, n - 1))

    if desvio <= 0:
        raise ValueError("o desvio padrão deve ser positivo")

    erro_padrao = desvio / math.sqrt(n) * fator_correcao(n, N)
    margem_erro = valor_critico * erro_padrao

    return {
        "parametro": "média (μ)",
        "distribuicao": distribuicao,
        "motivo": motivo,
        "valor_critico": valor_critico,
        "estimativa_pontual": media,
        "erro_padrao": erro_padrao,
        "margem_erro": margem_erro,
        "limite_inferior": media - margem_erro,
        "limite_superior": media + margem_erro,
    }


# IC para a proporção
# sucessos: quantos elementos da amostra têm o atributo
def ic_proporcao(n, sucessos, nivel_confianca, N=None):
    verifica_nivel(nivel_confianca)
    if n <= 0:
        raise ValueError("n deve ser positivo")
    if sucessos < 0 or sucessos > n:
        raise ValueError("sucessos deve estar entre 0 e n")

    alfa = 1 - nivel_confianca
    p_chapeu = sucessos / n

    # condição para usar a aproximação pela normal (aula 08)
    aviso = None
    if n * p_chapeu <= 5 or n * (1 - p_chapeu) <= 5:
        aviso = "np ou n(1-p) <= 5: a aproximação pela normal pode não ser boa"

    valor_critico = float(stats.norm.ppf(1 - alfa / 2))
    erro_padrao = math.sqrt(p_chapeu * (1 - p_chapeu) / n) * fator_correcao(n, N)
    margem_erro = valor_critico * erro_padrao

    # a proporção não pode sair de [0, 1]
    limite_inferior = max(0, p_chapeu - margem_erro)
    limite_superior = min(1, p_chapeu + margem_erro)

    return {
        "parametro": "proporção (p)",
        "distribuicao": "Z",
        "motivo": "aproximação da binomial pela normal",
        "valor_critico": valor_critico,
        "estimativa_pontual": p_chapeu,
        "erro_padrao": erro_padrao,
        "margem_erro": margem_erro,
        "limite_inferior": limite_inferior,
        "limite_superior": limite_superior,
        "aviso": aviso,
    }


# IC para a variância (população normal)
# o intervalo não é simétrico, então a margem de erro tem dois lados
def ic_variancia(n, variancia_amostral, nivel_confianca):
    verifica_nivel(nivel_confianca)
    if n < 2:
        raise ValueError("n deve ser pelo menos 2")
    if variancia_amostral <= 0:
        raise ValueError("a variância amostral deve ser positiva")

    alfa = 1 - nivel_confianca
    gl = n - 1

    # q: ponto da direita (área α/2 acima) e q_linha: ponto da esquerda (área α/2 abaixo)
    q = float(stats.chi2.ppf(1 - alfa / 2, gl))
    q_linha = float(stats.chi2.ppf(alfa / 2, gl))

    limite_inferior = gl * variancia_amostral / q
    limite_superior = gl * variancia_amostral / q_linha

    return {
        "parametro": "variância (σ²)",
        "distribuicao": "Qui-quadrado",
        "motivo": f"gl = {gl}",
        "valor_critico": (q_linha, q),
        "estimativa_pontual": variancia_amostral,
        "margem_erro": (variancia_amostral - limite_inferior, limite_superior - variancia_amostral),
        "limite_inferior": limite_inferior,
        "limite_superior": limite_superior,
    }


# mostra o resultado de um IC de forma organizada
def mostra_ic(resultado):
    print(f"IC para {resultado['parametro']}")
    print(f"  distribuição:       {resultado['distribuicao']} -> {resultado['motivo']}")
    print(f"  estimativa pontual: {resultado['estimativa_pontual']:.4f}")

    margem = resultado["margem_erro"]
    if isinstance(margem, tuple):
        print(f"  margem de erro:     -{margem[0]:.4f} / +{margem[1]:.4f}")
    else:
        print(f"  margem de erro:     {margem:.4f}")

    print(f"  intervalo:          [{resultado['limite_inferior']:.4f} ; {resultado['limite_superior']:.4f}]")

    if resultado.get("aviso"):
        print(f"  aviso: {resultado['aviso']}")
    print()
