# Parte D - Correlação e regressão linear simples (aula 11)

import math
from scipy import stats
from intervalos import verifica_nivel
from testes import verifica_alternativa, decide_simetrica, monta_resultado, SIMBOLOS_H1


# confere se x e y formam pares válidos
def verifica_pares(x, y):
    if len(x) != len(y):
        raise ValueError("x e y devem ter o mesmo tamanho")
    if len(x) < 3:
        raise ValueError("são necessários pelo menos 3 pares (x, y)")


# somatórios usados na correlação e na regressão (aula 11)
def somatorios(x, y):
    n = len(x)
    soma_x = sum(x)
    soma_y = sum(y)
    soma_x2 = 0
    soma_y2 = 0
    soma_xy = 0
    for i in range(n):
        soma_x2 += x[i] ** 2
        soma_y2 += y[i] ** 2
        soma_xy += x[i] * y[i]

    # somas dos quadrados dos desvios
    sxx = soma_x2 - soma_x ** 2 / n
    syy = soma_y2 - soma_y ** 2 / n
    sxy = soma_xy - soma_x * soma_y / n

    return {
        "n": n, "soma_x": soma_x, "soma_y": soma_y,
        "soma_x2": soma_x2, "soma_y2": soma_y2, "soma_xy": soma_xy,
        "sxx": sxx, "syy": syy, "sxy": sxy,
    }


# coeficiente de correlação linear de Pearson (r)
def correlacao(x, y):
    verifica_pares(x, y)
    s = somatorios(x, y)
    if s["sxx"] == 0 or s["syy"] == 0:
        raise ValueError("x ou y é constante, a correlação não existe")
    return s["sxy"] / math.sqrt(s["sxx"] * s["syy"])


# teste de hipótese para a correlação populacional (H0: ρ = 0)
# t = r √(n-2) / √(1 - r²), com gl = n - 2
def teste_correlacao(r, n, alfa=0.05, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if n < 3:
        raise ValueError("n deve ser pelo menos 3")
    if r <= -1 or r >= 1:
        raise ValueError("r deve estar entre -1 e 1 (sem incluir os extremos)")

    gl = n - 2
    estatistica = r * math.sqrt(gl) / math.sqrt(1 - r ** 2)
    critico, p_valor, rejeita, regra = decide_simetrica(estatistica, stats.t(gl), alfa, alternativa)

    h0 = "ρ = 0  (X e Y não correlacionadas)"
    h1 = f"ρ {SIMBOLOS_H1[alternativa]} 0"
    motivo = f"r = {r:.4f}, gl = n - 2 = {gl}"
    return monta_resultado(h0, h1, "t", motivo, estatistica, critico, p_valor, rejeita, regra, alfa)


# regressão linear simples pelo método dos mínimos quadrados: ŷ = b0 + b1.x
# também calcula R², o teste de H0: β1 = 0 e o IC para β1
def regressao_linear(x, y, alfa=0.05):
    verifica_nivel(alfa)
    verifica_pares(x, y)
    s = somatorios(x, y)
    n = s["n"]

    denominador = n * s["soma_x2"] - s["soma_x"] ** 2
    if denominador == 0:
        raise ValueError("todos os valores de x são iguais, não dá para ajustar uma reta")

    # coeficientes (derivadas parciais igualadas a zero)
    b1 = (n * s["soma_xy"] - s["soma_x"] * s["soma_y"]) / denominador
    b0 = (s["soma_y"] - b1 * s["soma_x"]) / n

    # somas de quadrados e coeficiente de determinação
    sq_total = s["soma_y2"] - s["soma_y"] ** 2 / n
    sq_erro = s["soma_y2"] - b0 * s["soma_y"] - b1 * s["soma_xy"]
    if sq_total == 0:
        raise ValueError("todos os valores de y são iguais")
    r2 = (sq_total - sq_erro) / sq_total

    # r tem o mesmo sinal de b1
    r = math.sqrt(max(0, r2))
    if b1 < 0:
        r = -r

    # inferência sobre a inclinação (β1), t com gl = n - 2
    gl = n - 2
    if gl > 0 and sq_erro > 0:
        erro_padrao_b1 = math.sqrt(sq_erro / gl) * math.sqrt(n / denominador)
        t_calculado = b1 / erro_padrao_b1
        t_critico = float(stats.t.ppf(1 - alfa / 2, gl))
        p_valor = 2 * float(stats.t.sf(abs(t_calculado), gl))
        ic_b1 = (b1 - t_critico * erro_padrao_b1, b1 + t_critico * erro_padrao_b1)
        rejeita = abs(t_calculado) > t_critico
    else:
        # pontos exatamente em cima da reta: não sobra erro para estimar
        erro_padrao_b1 = 0
        t_calculado = math.inf
        t_critico = float(stats.t.ppf(1 - alfa / 2, gl))
        p_valor = 0
        ic_b1 = (b1, b1)
        rejeita = True

    if rejeita:
        conclusao = (f"Rejeita H0: β1 = 0 ao nível de {alfa * 100:g}%. "
                     f"Existe relação linear entre X e Y.")
    else:
        conclusao = (f"Não rejeita H0: β1 = 0 ao nível de {alfa * 100:g}%. "
                     f"Não há evidência de relação linear entre X e Y.")

    return {
        "n": n,
        "b0": b0,
        "b1": b1,
        "equacao": f"ŷ = {b0:.4f} + ({b1:.4f}) x",
        "r": r,
        "r2": r2,
        "sq_total": sq_total,
        "sq_erro": sq_erro,
        "erro_padrao_b1": erro_padrao_b1,
        "t_calculado": t_calculado,
        "t_critico": t_critico,
        "gl": gl,
        "p_valor": p_valor,
        "ic_b1": ic_b1,
        "nivel_confianca_ic": 1 - alfa,
        "rejeita_h0": rejeita,
        "conclusao": conclusao,
    }


# usa a reta ajustada para prever y a partir de um novo x
def prever(modelo, x):
    return modelo["b0"] + modelo["b1"] * x


# diagrama de dispersão com a reta (opcional, usa matplotlib)
# se arquivo for informado, salva a imagem em vez de abrir a janela
def grafico_regressao(x, y, modelo, titulo="Regressão linear", nome_x="x", nome_y="y", arquivo=None):
    import matplotlib.pyplot as plt

    x_reta = [min(x), max(x)]
    y_reta = [prever(modelo, x_reta[0]), prever(modelo, x_reta[1])]

    plt.figure()
    plt.plot(x, y, "o", label="dados")
    plt.plot(x_reta, y_reta, "r-", label=f"{modelo['equacao']}   R² = {modelo['r2']:.4f}")
    plt.title(titulo)
    plt.xlabel(nome_x)
    plt.ylabel(nome_y)
    plt.grid()
    plt.legend()

    if arquivo:
        plt.savefig(arquivo)
        plt.close()
    else:
        plt.show()


# mostra o resultado da regressão de forma organizada
def mostra_regressao(modelo):
    print(f"  reta ajustada:     {modelo['equacao']}")
    print(f"  r = {modelo['r']:.4f}    R² = {modelo['r2']:.4f} ({modelo['r2'] * 100:.2f}% da variação de y explicada por x)")
    print(f"  SQTot = {modelo['sq_total']:.4f}    SQE = {modelo['sq_erro']:.4f}")
    print(f"  teste H0: β1 = 0 -> t = {modelo['t_calculado']:.4f}, t crítico = {modelo['t_critico']:.4f} "
          f"(gl = {modelo['gl']}), p-valor = {modelo['p_valor']:.6f}")
    ic = modelo["ic_b1"]
    print(f"  IC {modelo['nivel_confianca_ic'] * 100:g}% para β1: [{ic[0]:.4f} ; {ic[1]:.4f}]")
    print(f"  conclusão:         {modelo['conclusao']}")
    print()
