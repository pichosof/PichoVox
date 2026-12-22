# Tradução de voz ao vivo — laboratório

O PichoVox possui comandos para uma direção (`live`) e duas direções (`call`). O worker persistente compartilha os modelos ASR, Marian e Piper e mantém o estado VAD separado para cada sessão. A implementação produz fala traduzida após commits de segmentos de voz, com aquisição contínua durante a inferência e fila de saída independente.

## Dispositivos de uma chamada

Preencha `scripts/audio.local.psd1` usando o [modelo de configuração](../scripts/audio.example.psd1) e os nomes de `diagnose`. Confira as [duas rotas](../README.md#como-ligar-o-audio). O aplicativo deve receber o microfone de `CABLE Output` e reproduzir as falas remotas na mesma saída configurada em `RemoteOutput`. Essa saída precisa estar isolada dos padrões de reprodução e do headset.

## Núcleo Rust com NVIDIA NeMo-Speech.cpp

Para compilar no Windows x64, use Rust estável com o alvo MSVC e o linker do Visual Studio Build Tools. Mantenha a instalação local do .NET e o ambiente de [inferência local](inference-local.md) com Silero, Marian, Piper e os modelos verificados. Consulte os [links diretos para as versões testadas](../README.md#nemotron-e-rust).

| Origem | Destino |
|---|---|
| [NeMo-Speech.cpp 0.3.1, ZIP Windows x86_64 CUDA](https://github.com/NVIDIA/NeMo-Speech.cpp/releases/tag/v0.3.1) | `.tools\nemo\cuda.zip` |
| [Nemotron 3.5 ASR Streaming 0.6B, GGUF Q8_0](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | `models\artifacts\nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` |

O script valida o ZIP, o GGUF e as DLLs ASR com os hashes de [nemotron.json](../models/nemotron.json), extrai o SDK local e compila em modo offline. Execute novamente ao alterar o Rust. Feche o PichoVox antes da recompilação.

```powershell
.\scripts\build-nemo.ps1
.\scripts\start-call.ps1 -Model nemotron -Check
```

Aguarde `CHECK OK`. O diagnóstico prepara os dispositivos sem iniciar captura. O campo `"core":"rust"` identifica o núcleo. Quando a GPU e o revisor estão disponíveis, aparecem `"device":"cuda"` e `"reviewer":"whisper-small"`. Com `-Device auto`, o motor tenta CUDA e pode usar CPU caso a inicialização da GPU falhe. Use `-Device cuda` para exigir a GPU.

## Iniciar e parar

No PowerShell, na raiz do projeto e com a solução Release compilada, execute o comando abaixo para iniciar a captura assim que o preparo terminar.

```powershell
.\scripts\start-call.ps1 -Model nemotron -Profile balanced -Captions
```

O Nemotron executa automaticamente um ensaio completo de tradução por direção antes de `READY`. O ensaio usa frases sintéticas em memória, passa pelo Silero, Rust, revisão seletiva, Marian e Piper e descarta todo o áudio gerado. Os contadores de segmentos começam do zero na captura real. Cada linha `Warmup` informa o custo do aquecimento. Para comparar com o aquecimento básico antigo, use `-NoWarmup`.

Se quiser deixar os modelos carregados antes de uma reunião, use o modo de espera em um console interativo.

```powershell
.\scripts\start-call.ps1 -Model nemotron -Profile balanced -Standby -Captions
```

Aguarde `STANDBY` e pressione Enter quando quiser iniciar. A captura ainda estará desligada durante a espera e o temporizador da chamada começa após Enter. Ctrl+C encerra o processo e libera os modelos. O modo conserva os pesos em RAM e VRAM enquanto o processo está aberto, mas a GPU pode reduzir a frequência durante períodos ociosos.

O console mostra a verificação dos modelos, o carregamento, o aquecimento e a preparação dos dispositivos. Após reiniciar o computador, a primeira carga pode demorar mais. Durante a espera, o launcher exibe o progresso e o tempo decorrido. Para verificar o mesmo modelo sem iniciar a captura, acrescente `-Check` ao comando.

`-Captions` exibe o texto traduzido no console local. Sem a opção, os estados e métricas não contêm falas. Use `M` para mute de ambas as direções, `1` para PT→EN, `2` para EN→PT e `Ctrl+C` para encerrar. A mensagem `READY` indica que a captura já está ativa. A captura, tradução e saída são mantidas em memória, sem salvar WAV durante a sessão.

Para trocar de microfone em uma execução, passe `-Microphone '<NOME_EXATO>'`. A duração padrão do script é de 30 min. Ajuste com `-Seconds` até 3600 s. Sem `-Model` o script usa Whisper Small, exceto com `-Profile speculative` ou `-Names`, que selecionam Nemotron. A opção `nemotron` vale para `live`, `call` e `call-test`. Para traduzir arquivos, mantenha Whisper.

### Nomes e termos da conversa

```powershell
.\scripts\start-call.ps1 -Profile speculative -Names 'Mariana','PichoVox','Curitiba' -Standby -Captions
```

A opção `-Names` aumenta o peso dos termos no reconhecimento do NeMo nas duas direções. Aceita até 32 nomes ou expressões, com até 128 bytes UTF-8 por entrada. Na CLI, use `--names "Mariana,PichoVox,Curitiba"`. O revisor conserva nomes já identificados. O reconhecimento continua sujeito a erros, sobretudo com nomes parecidos com palavras comuns. O vocabulário vale só para a execução atual. Os argumentos podem ficar no histórico do terminal.

Os IDs podem ser consultados pelo comando `devices`. O comando abaixo abre uma única direção e inicia a captura do microfone ao terminar o preparo.

```powershell
$dotnet = '.\.tools\dotnet\dotnet.exe'
& $dotnet run --project src/PichoVox.Cli -c Release -- live --capture '<ID_MIC>' --render '<ID_CABLE_INPUT>' --direction pt-en --profile balanced --seconds 60
```

## Perfis do Nemotron

| Perfil | Pausa mínima para texto estável | Referência para fala contínua | Conferência |
|---|---:|---:|---|
| `turbo` | 288 ms | 8 palavras | Desligada |
| `balanced` | 320 ms | 10 palavras | Se disponível |
| `speculative` | 320 ms para fechar o trecho | 10 palavras, com saída antecipada | Se disponível |
| `precision` | 512 ms | 16 palavras | Se disponível |

Para fechar um trecho durante uma pausa curta, o texto precisa ficar estável por 224 ms. Trechos de uma ou duas palavras aguardam 576 ms de silêncio para dar tempo de reconhecer uma possível negação. O núcleo pode enviar orações já confirmadas antes disso. O reconhecimento conserva contexto por até 960 ms de silêncio. Depois de 10 s de áudio, procura renovar o contexto nas pausas para reduzir cortes no meio das palavras. O limite absoluto é 24 s. Se o loopback parar de enviar áudio, a CLI também pode solicitar o fechamento. A velocidade da voz varia com a fila, com `length_scale` de 0,78 até 0,72 em Balanced.

Se o NeMo revisar palavras já faladas, a sessão tenta continuar pela parte nova. `AsrRealignments` conta os realinhamentos bem-sucedidos. `AsrSkippedTails` conta os finais incertos que a sessão precisou omitir para evitar repetir uma fala. Um valor acima de zero nesse segundo contador indica possível perda de palavras. Esses contadores aparecem no estado e no resumo final, sem registrar o conteúdo.

Com CUDA e Whisper Small verificado, Balanced, Speculative e Precision podem conferir frases inteiras de 0,7 a 5,5 s que contenham sinais de horário, quantidade, prazo ou negação. Uma janela de áudio recente por direção fica apenas em memória. Uma segunda leitura precisa se parecer com o texto original e preservar dígitos já reconhecidos e negações. A correção é heurística. Frases divididas entre trechos podem ficar sem conferência. No teste curto em português, o Turbo omitiu a quantidade 23 e perdeu a meia hora de 9h30. Por isso, prefira Balanced.

### Tradução especulativa durante a fala

```powershell
.\scripts\start-call.ps1 -Profile speculative -Device cuda -Check
.\scripts\start-call.ps1 -Profile speculative -Standby -Captions
```

O núcleo Rust mantém os limites de frase do Balanced e envia hipóteses parciais do Nemotron. O Marian local estima a tradução provável do que já chegou. O Piper pode preparar a abertura e as continuações em memória. Para falar antes de fechar o trecho, a transcrição precisa crescer com novas palavras e duas traduções sucessivas precisam concordar nos mesmos tokens até uma fronteira de palavra. A última palavra da hipótese atual fica em espera. Por exemplo, “Let's discuss it” e “Let's discuss the…” permitem começar com “Let's discuss”. A parte variável continua em avaliação.

Quando um par de palavras se repete na chamada, um modelo estatístico de trigramas pode prever a palavra seguinte para preparar a voz. A previsão exige pelo menos duas ocorrências do mesmo complemento e frequência mínima de 80% para aquele par. Somente traduções do áudio reconhecido podem confirmar a saída. Cada direção guarda até 256 trigramas em memória, descarta o histórico no mute e ao encerrar, e começa a captura sem exemplos do aquecimento. Nenhum treinamento ou download adicional é necessário.

Em cada direção, o worker conserva apenas a previsão em processamento e a atualização mais recente. Falar um trecho fixa seus tokens no Marian com `target_prefix`. A continuação usa o contexto da frase e sintetiza só a parte nova. Se o início mudar antes da confirmação, o áudio incompatível é descartado. Mute limpa as previsões e a fila de reprodução. Os rascunhos ficam fora das legendas.

O perfil usa blocos de 32 ms e reduz o silêncio nas extremidades da síntese. As regras adiam a antecipação ao detectar sinais de negação, quantidades, horários, nomes prováveis ou fila alta. A revisão posterior preserva o contexto da frase, mas uma palavra que já saiu pelo cabo é irreversível. Correções tardias, nomes sem maiúsculas e mudanças na ordem das palavras ainda podem produzir erros ou pausas perceptíveis. Use `-Model nemotron -Profile balanced` para voltar à tradução sem antecipação.

No resumo de cada direção, `LatencySummary.FirstOutputMs` mede o tempo desde o início estimado de cada trecho original até a primeira leitura de áudio pelo render local. Compare esse campo entre perfis. `SourceUnits` conta esses trechos, `EarlyChunks` conta partes antecipadas e `ReusedPredictions` conta áudios preparados e de fato aproveitados. `FromSpeechStartMs` inclui também as continuações, identificadas por `Continuation`. A medição exclui o aquecimento e o transporte até o interlocutor.

## Perfis do Whisper

| Perfil | Pausa de commit aproximada | Limite do trecho |
|---|---:|---:|
| Turbo | 256 ms | 2,4 s |
| Balanced | 256 ms | 4,0 s |
| Precision | 608 ms | 5,98 s |

O Silero usa janelas de 512 amostras (32 ms) e estado recorrente próprio por sessão. A captura é normalizada para PCM16 mono 16 kHz com resampling WDL preservando estado. Os commits são imutáveis e ordenados por ID. O programa prioriza as pausas e limita a fala contínua à duração máxima do perfil. Esse corte pode dividir uma palavra ou reduzir o contexto. O caminho Whisper traduz cada trecho fechado. As hipóteses parciais são exclusivas do caminho Nemotron.

Há limitação de cinco segundos de fila de captura e oito segundos de fila de reprodução por direção. Sobrecarga, falha do motor ou dispositivo encerra a operação com erro explícito. Ao mutar, o áudio pendente é descartado e o estado VAD é limpo. O worker usa PCM binário em stdio privado, com uma requisição por vez e até duas sessões independentes dentro de um único processo. Assim, não se carrega uma cópia da GPU por sentido.

A síntese ao vivo usa comprimento de fala Piper 0,78 (Turbo e Balanced) ou 0,95 (Precision), com ajuste moderado em função da fila de reprodução e limite inferior de 0,75. Isso reduz acúmulo quando a tradução fica mais longa que o original. A tradução por arquivo conserva a velocidade padrão das vozes.

O Balanced atualizado envia duas janelas VAD por mensagem (64 ms), encerra a espera de loopback inativo após cerca de 300 ms, usa inferência Silero em lote mantendo seu estado e decodifica segmentos Whisper sem tokens de timestamp, com busca beam 2 e no máximo duas temperaturas. O limite de contexto de quatro segundos foi preservado após testes mostrarem erros de sentido em cortes mais agressivos.

## Testes sintéticos

```powershell
& .\.tools\inference\Scripts\python.exe workers/inference-python/generate_live_fixtures.py
& .\.tools\dotnet\dotnet.exe run --project src/PichoVox.Cli -c Release -- live --capture '<ID_RENDER_RESERVADO>' --render '<ID_CABLE_INPUT>' --loopback --direction pt-en --fixture 'benchmarks/local/live-fixtures/pt-long.wav' --profile balanced --seconds 24 --captions
```

O comando `call-test` aceita dois WAVs explícitos para injetar sinais sintéticos simultâneos em dois endpoints virtuais e exercitar o mesmo caminho de tradução bidirecional. Ele requer `--mic <ID_RENDER_1> --remote <ID_RENDER_2> --headset <ID_HEADSET> --pt-fixture <WAV> --en-fixture <WAV>`. Adicione `--model nemotron --device cuda` a `live` ou `call-test` para testar o novo núcleo.

Para testar os mesmos WAVs em memória, com GPU e sem abrir dispositivos, siga o [plano de testes](test-plan.md).

As métricas finais calculam latência da primeira leitura de PCM no render, em relação ao início e fim estimados da fala capturada e ao commit da segmentação. Não medem o instante de chegada do som ao ouvido remoto. Considere também os buffers dos dispositivos e da aplicação de conferência.

Em trechos parciais o núcleo estima os limites pelas pausas e pela primeira aparição das palavras. `AsrMs` acumula o trabalho do reconhecimento durante a fala e inclui `ReviewMs`. `PlaybackWaitMs` mede a espera do áudio já sintetizado até a primeira leitura. Como as operações podem ocorrer em paralelo, somar suas durações não dá a latência percebida.
