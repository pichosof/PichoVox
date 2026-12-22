# Plano de testes

## Sem dispositivos e sem modelos

A [integração contínua](../.github/workflows/ci.yml) restaura a solução em modo bloqueado, compila .NET e Rust, instala as dependências de teste Python e roda as suítes no Windows. Consulte os [comandos locais](../README.md#executar-os-testes).

- **.NET** verifica alinhamento de frames PCM, limites do buffer circular, silêncio em falta de dados, limpeza, resampling e prevenção de circuitos de áudio diretos.
- **Rust** verifica segmentação, janelas de contexto, revisões parciais e tardias, omissão de finais incertos e retomada do reconhecimento. Os testes de sessão usam um reconhecedor controlado.
- **Python** verifica protocolo, operação offline, VAD, revisão de frases, vocabulário, estabilidade de prefixos e descarte de previsões. Os dois testes de GPU ficam desativados por padrão.

## Integração com GPU sem captura de áudio

Após o [preparo do Nemotron](../README.md#nemotron-e-rust) e dos modelos de base, rode os dois sentidos em memória com os perfis `balanced` e `speculative`. O gerador usa textos sintéticos e grava os WAVs em `benchmarks/local/live-fixtures`.

```powershell
$python = '.\.tools\inference\Scripts\python.exe'
& $python workers/inference-python/generate_live_fixtures.py
$anterior = $env:PICHOVOX_TEST_CUDA
try {
    $env:PICHOVOX_TEST_CUDA = '1'
    & $python -m pytest tests/inference/test_nemo_cuda.py -q
} finally {
    $env:PICHOVOX_TEST_CUDA = $anterior
}
```

## Windows e áudio real

Comece com a conferência fechada. Siga a [configuração do Windows](windows-setup.md) e o [guia de tradução ao vivo](live-setup.md). Os testes de transporte reproduzem sinais. O teste de microfone exige uma ação explícita.

| Teste | Resultado esperado |
|---|---|
| `diagnose` e `devices` | Microfone e headset ativos. Cabo detectado nos dois sentidos. Saída reservada independente dos padrões. |
| `probe` e `probe-isolation` | Sinal recebido no cabo, loopback separado e `Success = true`. |
| `start-call.ps1 -Check` | Modelos e rotas preparados. `CHECK OK` sem iniciar a captura. |
| `live` com WAV sintético | Partes em ordem, conclusão da fila e conteúdo coerente. Compare os [tempos por trecho](latency.md). |
| `call-test` com dois WAVs | Ambas as rotas terminam sem descarte. Confira a reprodução no headset e o sinal do cabo. |
| `-Standby` e mute | Captura começa após Enter. As rotas silenciadas descartam o áudio pendente. O áudio antigo não volta ao reativar. |
| Falha de dispositivo | A sessão termina com erro explícito, sem redirecionar para outro dispositivo ou repassar a voz original. |
| Aplicativo de reunião | Validar individualmente microfone, saída, isolamento, eco e inteligibilidade. Começar por uma reunião de teste com participantes informados. |

Ainda é preciso validar conversas prolongadas com interrupções e falas simultâneas e medir o atraso até o ouvido remoto. O histórico de testes sintéticos fica em [resultados de latência](latency.md).
