// Web Worker: carrega o Python (Pyodide) e roda o programa MEF fora da tela principal
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

let pyodide = null;

const RUNNER = `
import json, os, shutil, io, contextlib
import js
import mef_pavimento as m

def _etapa(txt):
    js.postMessage(js.JSON.parse(json.dumps({"tipo": "progresso", "texto": txt})))

_ultimo = {}

def redesenhar(jan_json):
    if not _ultimo:
        raise RuntimeError("Calcule primeiro")
    res = _ultimo["res"]
    res["cfg"]["graficos"] = json.loads(jan_json)
    pasta = "/saida"
    _etapa("Redesenhando as figuras com a nova janela…")
    with contextlib.redirect_stdout(io.StringIO()):
        m.graficos(res, _ultimo["crit"], _ultimo["pontos"], pasta)
    return sorted(os.listdir(pasta))

def rodar(cfg_json, validar, graficos):
    cfg = m.mesclar(m.CONFIG_PADRAO, json.loads(cfg_json))
    pasta = "/saida"
    shutil.rmtree(pasta, ignore_errors=True)
    os.makedirs(pasta)
    cfg["saida"] = pasta
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if validar:
            _etapa("Validando com Boussinesq (semi-espaço)…")
            print(m.validar(pasta))
        _etapa("Montando a malha e resolvendo o sistema…")
        res = m.resolver(cfg)
        _etapa("Calculando respostas críticas e zonas…")
        crit = m.respostas_criticas(res)
        tabela, pontos = m.analisar_zonas(res)
        texto = m.relatorio(res, crit, tabela, pasta)
        _ultimo.update(res=res, crit=crit, pontos=pontos)
        Wext = m.trabalho_externo(res)
        extra = f"Verificação de energia: ½·∫q·w dA (trabalho externo) = {Wext:.3f} J"
        with open(os.path.join(pasta, "relatorio.txt"), "a", encoding="utf-8") as f:
            f.write(extra + "\\n")
        if graficos:
            _etapa("Desenhando as figuras…")
            m.graficos(res, crit, pontos, pasta)
    return sorted(os.listdir(pasta))
`;

async function iniciar() {
  postMessage({ tipo: "progresso", texto: "Baixando o Python para o navegador (só na 1ª vez)…" });
  pyodide = await loadPyodide({ indexURL: PYODIDE });
  postMessage({ tipo: "progresso", texto: "Baixando numpy, scipy e matplotlib…" });
  await pyodide.loadPackage(["numpy", "scipy", "matplotlib"]);
  const codigo = await (await fetch("mef_pavimento.py")).text();
  pyodide.FS.writeFile("/home/pyodide/mef_pavimento.py", codigo);
  pyodide.runPython(RUNNER);
  postMessage({ tipo: "pronto" });
}

const prontoP = iniciar().catch((e) => postMessage({ tipo: "erro", texto: String(e) }));

onmessage = async (ev) => {
  await prontoP;
  if (!pyodide) return;
  const { acao, cfg, validar, graficos, janela } = ev.data;
  const t0 = performance.now();
  try {
    let nomes;
    if (acao === "redesenhar") {
      const f = pyodide.globals.get("redesenhar");
      nomes = f(JSON.stringify(janela)).toJs(); f.destroy();
    } else {
      const rodar = pyodide.globals.get("rodar");
      nomes = rodar(JSON.stringify(cfg), !!validar, graficos !== false).toJs();
      rodar.destroy();
    }
    const arquivos = {};
    for (const n of nomes) arquivos[n] = pyodide.FS.readFile("/saida/" + n);
    postMessage({ tipo: "resultado", acao: acao || "calcular", arquivos, segundos: (performance.now() - t0) / 1000 });
  } catch (e) {
    postMessage({ tipo: "erro", texto: String(e) });
  }
};
