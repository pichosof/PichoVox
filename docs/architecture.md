# Arquitetura local

O aplicativo C# controla os dispositivos e mantém as filas de captura e reprodução separadas da inferência. A tradução ao vivo usa um processo Python persistente por chamada. Com `-Model nemotron`, ele carrega o núcleo Rust pela ABI C e atende as duas direções pelo mesmo canal local.

```mermaid
flowchart TD
    A["WASAPI · microfone ou loopback reservado"] --> B["PCM mono 16 kHz e Silero"]
    B --> C["Rust e Nemotron incremental"]
    B --> W["Whisper por segmentos"]
    C --> Review["Revisão opcional com Whisper Small"]
    Review --> MT["Marian e Piper por direção"]
    W --> MT
    MT -->|PT para EN| D["CABLE Input → CABLE Output → microfone da reunião"]
    MT -->|EN para PT| F["Headset"]
```

Para receber áudio com um único cabo, a conferência precisa direcionar a reprodução para outro endpoint reservado. O laboratório permite a captura WASAPI loopback desse endpoint e a reprodução no headset. A alternativa só é válida quando o endpoint está dedicado à conferência, sem reprodução acústica audível. A compatibilidade depende do computador e do aplicativo.

Os [diagramas de envio e retorno](../README.md#como-ligar-o-audio) mostram a distribuição física dos dispositivos.

## Organização

| Projeto | Responsabilidade |
|---|---|
| `PichoVox.Core` | Buffer PCM, formatos e contratos incrementais |
| `PichoVox.Audio.Windows` | Endpoints, WASAPI shared mode, conversão e prova sintética |
| `PichoVox.Cli` | Diagnóstico e operação explícita do laboratório |
| `workers/inference-python` | Provisionamento verificado, protocolo local, VAD, ASR, MT, TTS e benchmarks por arquivo |
| `workers/pichovox-core` | Biblioteca Rust de streaming, controle do VAD, estados de reconhecimento NeMo, segmentação e velocidade da voz |
| `PichoVox.Core.Tests` | Testes sem hardware do buffer |
| `PichoVox.Audio.Tests` | Testes sem hardware de conversão e regras de roteamento |
| `tests/inference` | Fixtures sintéticas e testes sem dispositivo do worker |

## Reconhecimento incremental

As chamadas ao SDK ficam na thread que atende o protocolo binário do worker. O modelo é compartilhado e cada sentido mantém seu próprio reconhecedor de fluxo, histórico de fala e fila. O Rust combina as probabilidades do Silero com 192 ms de áudio anterior ao início de voz. O SDK recebe áudio continuamente e produz hipóteses em passos de 160 ms. Esse passo descreve o reconhecimento e não mede a latência total.

O núcleo compara as palavras de hipóteses consecutivas. Pode liberar uma oração confirmada antes do fim da fala ou fechar uma frase durante uma pausa. Para renovar o contexto do reconhecedor, prefere pausas de 320 ms após cerca de 10 s e de 160 ms após 16 s. O limite de segurança para fala sem pausas é de 24 s.

Quando o SDK revisa palavras que já saíram, o núcleo procura a fronteira entre texto enviado e texto em aberto. A busca considera deslocamentos de até oito palavras e compara até seis palavras de cada lado. Exige pelo menos duas palavras coincidentes e uma única posição de maior concordância. A fronteira nunca recua para dentro do prefixo comum. O evento `realigned` atualiza os tempos, invalida previsões pendentes e preserva o prefixo já falado. A revisão do SDK pode acrescentar uma palavra mesmo depois de uma pausa curta.

Se a fronteira continuar ambígua, o reconhecedor pode receber correções durante até 32 quadros de 32 ms ou seis quadros de silêncio. Um resultado final ainda ambíguo produz `skipped`. O worker descarta o trecho incerto e suas previsões, mantém os trabalhos confirmados em ordem e aceita o próximo fluxo sem interromper a chamada. Os avisos de recuperação não recebem ID de áudio. Falhas do SDK, do transporte e dos dispositivos continuam visíveis.

Cada direção executa tradução e síntese em ordem enquanto o reconhecimento avança. A resposta pode sinalizar `pending` e a CLI envia `stream-poll` durante intervalos sem captura. Cada fila admite até oito tarefas de trechos confirmados e falha se a mais antiga exceder cinco segundos. O mute limpa os estados e desvincula resultados em andamento antes de aceitar novos trechos.

## Perfil experimental de tradução especulativa

Além dos trechos confirmados, o Rust envia eventos `draft` com o texto em aberto e `discard` para cancelar hipóteses ao fechar um fluxo sem texto final. Cada sessão mantém uma previsão em processamento e apenas a atualização mais recente. A mesma thread por direção executa Marian e Piper. Os eventos provisórios preservam a janela de revisão de áudio. Apenas a thread do protocolo atribui IDs e libera PCM.

O worker compara duas traduções de entradas sucessivas que cresceram sem revisar palavras anteriores. Ele exige concordância de tokens SentencePiece e fronteiras de palavras. O início precisa ter pelo menos duas palavras e as continuações antecipadas precisam de três. A decisão retém a última palavra e aplica filtros de risco. A fila de reprodução limita novas previsões a menos de 1.500 ms para a abertura e 900 ms para as continuações.

Na falta de contexto à direita para preparar a abertura, o worker pode estimar a palavra seguinte pelas frequências dos últimos 256 trigramas de trechos fechados elegíveis na mesma direção. É necessário observar o mesmo complemento pelo menos duas vezes e em 80% ou mais das ocorrências do par anterior. A hipótese ampliada serve apenas para escolher áudio a preparar. A comparação posterior utiliza o texto vindo do reconhecimento. O histórico fica na RAM e é limpo ao terminar o aquecimento, silenciar ou encerrar a sessão.

O Piper pode antecipar PCM de até 16 novos tokens. O reaproveitamento exige igualdade exata do trecho traduzido. Ao emitir áudio, os tokens passam a compor o `target_prefix` do Marian para a mesma unidade de origem. O fechamento traduz o texto completo após a revisão, quando disponível, e sintetiza apenas o sufixo. Um sufixo vazio ou só de pontuação termina a unidade sem novo ID. Os trechos marcados com `Continuation` compartilham o início da unidade e são excluídos de `FirstOutputMs`.

## Decisões

- [ADR 001 — Um cabo virtual gratuito](adr/001-single-free-cable.md)
- [ADR 002 — Processos e transporte local](adr/002-local-inference.md)
- [ADR 003 — Privacidade e controle](adr/003-privacy.md)
