# Medir a primeira saída de voz

A pergunta deste ensaio é quanto tempo passa entre alguém começar um trecho e a primeira parte da tradução chegar à saída local. É possível começar cedo e ainda acumular uma fila longa. Por isso a medida de início deve vir acompanhada do total de trechos, de descartes e de uma conferência do conteúdo.

## Método

- Windows 11 x64, Intel Core i5-11400H, 32 GB de RAM e NVIDIA RTX 3050 Laptop com 4 GB de VRAM.
- Nemotron 3.5 ASR Streaming 0.6B Q8_0 via Rust e NeMo-Speech.cpp em CUDA. Marian e Piper em CPU. Modelos aquecidos antes da captura.
- Um WAV sintético por idioma, injetado em uma saída reservada. A captura WASAPI por loopback alimentou uma rota `live` com reprodução da tradução no VB-CABLE. Cada direção foi medida separadamente.
- Nos ensaios curtos de 23 s, cada arquivo gerou seis unidades de origem. Nessa amostra, o P95 é o pior tempo observado em cada execução. Os intervalos no [README](../README.md#latencia) refletem variação entre execuções.
- `FirstOutputMs` mede a primeira leitura de PCM pelo render local desde o início estimado da fala. Exclui continuações, carregamento dos modelos, buffers posteriores, rede e processamento da conferência.

## Frases curtas e pausas

Tempos em milissegundos. “Primeira” é a primeira frase da execução. “P50” e “P95” consideram a primeira parte reproduzida de **cada** trecho de origem.

| Direção | Perfil | Primeira | P50 | P95 | Antecipadas | Áudios reutilizados | Reproduzidas |
|---|---|---:|---:|---:|---:|---:|---:|
| PT → EN | balanced | 3039 | 3007 | 3495 | 0 | 0 | 6 |
| PT → EN | speculative A | 1089 | 1506 | 2101 | 7 | 5 | 12 |
| PT → EN | speculative B | 1084 | 1476 | 2111 | 7 | 5 | 12 |
| PT → EN | speculative C | 1097 | 1513 | 2121 | 7 | 5 | 12 |
| EN → PT | balanced | 2932 | 2956 | 3315 | 0 | 0 | 6 |
| EN → PT | speculative A | 1140 | 2661 | 3088 | 2 | 1 | 8 |
| EN → PT | speculative B | 1127 | 2676 | 3046 | 3 | 2 | 9 |

A primeira frase em inglês começou em aproximadamente 1,1 s, enquanto a mediana dos trechos de volta ao português ficou perto de 2,7 s. Na volta, uma negação, uma quantidade e um nome limitaram a antecipação. Um dos trechos precisou esperar aproximadamente 2 s de reprodução anterior.

Os resultados comparam perfis completos. O especulativo também usa blocos menores e corta silêncio nas margens da síntese. Estes números não permitem atribuir o ganho a uma dessas mudanças isoladamente.

## Fala contínua

Uma sessão de 198 s usou o perfil `speculative`, vocabulário adicional e 13 repetições de uma amostra sintética em português com intervalos de 350 ms, totalizando 188,84 s de entrada. Houve 78 trechos de origem e 127 partes de áudio concluídas, sem descarte. O P50 foi de 2.055 ms e o P95 foi de 3.018 ms. O pico da fila de captura foi de 180 ms e o de reprodução foi de 2.418 ms.

Essa execução teve zero realinhamentos e zero finais omitidos. Os casos de revisão tardia são exercitados separadamente pelos testes de [política de segmentação](../workers/pichovox-core/src/policy.rs) e de [sessão](../workers/pichovox-core/src/session.rs). A medição contínua usa uma amostra distinta dos dois arquivos curtos versionados como texto.

## Comparar duas configurações

1. Prepare [Nemotron e Rust](../README.md#nemotron-e-rust), feche a conferência e verifique o isolamento das saídas.
2. Gere as entradas a partir das [frases de teste](../tests/inference/live-fixtures.json). Nas duas execuções, mantenha o mesmo WAV, hardware, dispositivo, aquecimento e duração.
3. Execute o comando abaixo com os IDs de `devices`. Troque somente `--profile balanced` por `--profile speculative` na segunda execução. Os dois ensaios reproduzem áudio sintético.
4. Compare `Final[].LatencySummary`, os contadores de recuperação do reconhecimento e as filas. Confira números, nomes, horários, negações e repetições nas legendas. Repita por idioma, trocando também o WAV ao mudar de direção.

```powershell
& .\.tools\inference\Scripts\python.exe workers/inference-python/generate_live_fixtures.py
& .\.tools\dotnet\dotnet.exe run --project src/PichoVox.Cli -c Release --no-build -- `
  live --capture '<ID_RENDER_RESERVADO>' --render '<ID_CABLE_INPUT>' --loopback `
  --direction pt-en --fixture 'benchmarks/local/live-fixtures/pt-long.wav' `
  --model nemotron --device cuda --profile balanced --seconds 23 --captions
```

Os [testes em memória](test-plan.md) permitem conferir o comportamento do pipeline sem tocar nos dispositivos. Uma chamada com pessoas, sobreposição de falas e rede acrescenta variáveis que estes ensaios locais não medem.
