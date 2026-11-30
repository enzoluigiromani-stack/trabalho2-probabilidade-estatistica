# Parte A - Intervalos de confiança (média, proporção e variância, com uma e duas amostras)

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


# ---------------------------------------------------------------
# DUAS AMOSTRAS (mesmos parâmetros comparados nos testes)
# ---------------------------------------------------------------

# IC para a diferença entre duas médias (μ1 - μ2), amostras independentes
# mesma escolha do teste: Z (σ conhecidas), t combinada (iguais) ou Welch (diferentes)
# variancias_iguais: True, False ou None (None = decide pelo teste F com α = 1 - nível)
def ic_duas_medias(n1, media1, n2, media2, nivel_confianca,
                   desvio_pop1=None, desvio_pop2=None,
                   desvio_amostral1=None, desvio_amostral2=None,
                   variancias_iguais=None):
    verifica_nivel(nivel_confianca)
    if n1 < 2 or n2 < 2:
        raise ValueError("cada amostra precisa ter pelo menos 2 elementos")

    alfa = 1 - nivel_confianca

    if desvio_pop1 is not None and desvio_pop2 is not None:
        if desvio_pop1 <= 0 or desvio_pop2 <= 0:
            raise ValueError("os desvios padrão devem ser positivos")
        erro_padrao = math.sqrt(desvio_pop1 ** 2 / n1 + desvio_pop2 ** 2 / n2)
        valor_critico = float(stats.norm.ppf(1 - alfa / 2))
        distribuicao = "Z"
        motivo = "variâncias populacionais conhecidas"

    elif desvio_amostral1 is not None and desvio_amostral2 is not None:
        if desvio_amostral1 <= 0 or desvio_amostral2 <= 0:
            raise ValueError("os desvios padrão devem ser positivos")
        s1 = desvio_amostral1 ** 2
        s2 = desvio_amostral2 ** 2

        # teste F bilateral: variância maior / menor, comparada com F(α/2)
        texto_f = ""
        if variancias_iguais is None:
            if s1 >= s2:
                f = s1 / s2
                f_critico = float(stats.f.ppf(1 - alfa / 2, n1 - 1, n2 - 1))
            else:
                f = s2 / s1
                f_critico = float(stats.f.ppf(1 - alfa / 2, n2 - 1, n1 - 1))
            variancias_iguais = f <= f_critico
            texto_f = f" (decidido pelo teste F, F = {f:.4f})"

        if variancias_iguais:
            gl = n1 + n2 - 2
            s2_combinada = (s1 * (n1 - 1) + s2 * (n2 - 1)) / gl
            erro_padrao = math.sqrt((1 / n1 + 1 / n2) * s2_combinada)
            motivo = f"variâncias desconhecidas e iguais{texto_f}, gl = {gl}"
        else:
            a = s1 / n1
            b = s2 / n2
            gl = (a + b) ** 2 / (a ** 2 / (n1 - 1) + b ** 2 / (n2 - 1))
            erro_padrao = math.sqrt(a + b)
            motivo = f"variâncias desconhecidas e diferentes{texto_f}, gl = {gl:.2f}"

        valor_critico = float(stats.t.ppf(1 - alfa / 2, gl))
        distribuicao = "t"
    else:
        raise ValueError("informe os dois desvios populacionais ou os dois desvios amostrais")

    diferenca = media1 - media2
    margem_erro = valor_critico * erro_padrao

    return {
        "parametro": "diferença de médias (μ1 - μ2)",
        "distribuicao": distribuicao,
        "motivo": motivo,
        "valor_critico": valor_critico,
        "estimativa_pontual": diferenca,
        "erro_padrao": erro_padrao,
        "margem_erro": margem_erro,
        "limite_inferior": diferenca - margem_erro,
        "limite_superior": diferenca + margem_erro,
    }


# IC para a diferença entre duas proporções (p1 - p2)
# no IC cada proporção usa o próprio p chapéu (não tem H0 para combinar as duas)
def ic_duas_proporcoes(n1, sucessos1, n2, sucessos2, nivel_confianca):
    verifica_nivel(nivel_confianca)
    if n1 <= 0 or n2 <= 0:
        raise ValueError("n1 e n2 devem ser positivos")
    if sucessos1 < 0 or sucessos1 > n1 or sucessos2 < 0 or sucessos2 > n2:
        raise ValueError("os sucessos devem estar entre 0 e n de cada amostra")

    alfa = 1 - nivel_confianca
    p1 = sucessos1 / n1
    p2 = sucessos2 / n2

    aviso = None
    if min(n1 * p1, n1 * (1 - p1), n2 * p2, n2 * (1 - p2)) <= 5:
        aviso = "np ou n(1-p) <= 5 em alguma amostra: a aproximação pela normal pode não ser boa"

    valor_critico = float(stats.norm.ppf(1 - alfa / 2))
    erro_padrao = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    diferenca = p1 - p2
    margem_erro = valor_critico * erro_padrao

    return {
        "parametro": "diferença de proporções (p1 - p2)",
        "distribuicao": "Z",
        "motivo": f"aproximação pela normal, p̂1 = {p1:.4f}, p̂2 = {p2:.4f}",
        "valor_critico": valor_critico,
        "estimativa_pontual": diferenca,
        "erro_padrao": erro_padrao,
        "margem_erro": margem_erro,
        "limite_inferior": diferenca - margem_erro,
        "limite_superior": diferenca + margem_erro,
        "aviso": aviso,
    }


# IC para a razão entre duas variâncias (σ1²/σ2²), populações normais
# usa a distribuição F; se o intervalo contém 1, as variâncias podem ser iguais
def ic_razao_variancias(n1, variancia1, n2, variancia2, nivel_confianca):
    verifica_nivel(nivel_confianca)
    if n1 < 2 or n2 < 2:
        raise ValueError("cada amostra precisa ter pelo menos 2 elementos")
    if variancia1 <= 0 or variancia2 <= 0:
        raise ValueError("as variâncias devem ser positivas")

    alfa = 1 - nivel_confianca
    gl1 = n1 - 1
    gl2 = n2 - 1
    razao = variancia1 / variancia2

    # pontos da F que deixam α/2 em cada cauda
    f_direita = float(stats.f.ppf(1 - alfa / 2, gl1, gl2))
    f_esquerda = float(stats.f.ppf(alfa / 2, gl1, gl2))

    limite_inferior = razao / f_direita
    limite_superior = razao / f_esquerda

    return {
        "parametro": "razão de variâncias (σ1²/σ2²)",
        "distribuicao": "F",
        "motivo": f"gl = {gl1} e {gl2}",
        "valor_critico": (f_esquerda, f_direita),
        "estimativa_pontual": razao,
        "margem_erro": (razao - limite_inferior, limite_superior - razao),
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
