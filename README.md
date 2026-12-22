# PichoVox

**Intérprete de voz local para conversas em português brasileiro e inglês no Windows 11.**

Você diz “vamos confirmar a reunião amanhã” em português. O PichoVox reconhece a fala, traduz e entrega a frase em inglês ao microfone virtual da chamada. Quando alguém responde em inglês, você ouve a tradução em português no headset. O aplicativo de reunião só precisa permitir a escolha do microfone e da saída de áudio.

O projeto está em fase experimental, com interface de linha de comando (CLI). Já é possível traduzir arquivos, operar uma ou duas direções ao vivo e preparar partes da tradução enquanto a pessoa ainda fala. A voz de saída é sintética. A inferência roda no computador depois da instalação dos modelos.

[Primeiro teste](#primeiro-teste) · [Áudio da chamada](#como-ligar-o-audio) · [Nemotron e Rust](#nemotron-e-rust) · [Operação](#operar-uma-chamada) · [Latência](#latencia) · [Diagnóstico](#diagnostico) · [Desenvolvimento](#desenvolvimento)

## Por onde começar

| Quero… | Caminho | O que preciso |
|---|---|---|
| Ouvir uma tradução sem entrar em reunião | [Traduzir um WAV sintético](#primeiro-teste) | .NET, Python e os modelos de base. CPU é suficiente para o teste. |
| Falar em português e enviar inglês | [Usar uma direção](#uma-direcao) | Microfone físico e um VB-CABLE gratuito. |
| Conversar nos dois sentidos | [Montar as duas rotas](#como-ligar-o-audio) | Também um headset e uma saída de reprodução independente, reservada à reunião. |
| Reduzir a espera pela primeira palavra | [Ativar o perfil especulativo](#nemotron-e-rust) | Núcleo Rust, SDK NeMo-Speech.cpp e modelo Nemotron. O caminho medido usa GPU NVIDIA. |

### Premissas do projeto

- O sentido é fixo por rota. O microfone local fornece português e o áudio remoto fornece inglês. Misturar os dois idiomas na mesma entrada pode prejudicar o reconhecimento.
- Um único VB-CABLE atende ao envio. Para a volta, o Windows permite ler o som de outra saída por WASAPI *loopback*. Tudo que tocar nessa saída entra na tradução. Por isso ela precisa ser exclusiva da conferência.
- Cada direção mantém seu estado de fala e sua fila. As duas compartilham os modelos na memória da mesma sessão. A aplicação limita as filas para evitar atraso crescente e encerra a operação em caso de sobrecarga.
- O objetivo é iniciar a fala traduzida em até **1,5 s na mediana**. Há um custo de esperar contexto suficiente para acertar uma negação, um horário ou um nome. Os [resultados medidos](#latencia) mostram onde a meta ainda fica distante.

## Primeiro teste

Use **PowerShell x64** na raiz do repositório. Este roteiro gera uma frase de teste com o próprio sintetizador e traduz um arquivo. Ele funciona sem microfone, VB-CABLE, GPU ou reunião aberta.

### 1. Preparar o ambiente

Use Windows 11 x64, Git e Python 3.12 x64 com o launcher `py`. O primeiro preparo usa internet para obter o SDK, pacotes NuGet e Python e os pesos dos modelos. Reserve vários GB livres para pacotes, cache e conversão local.

```powershell
git clone https://github.com/pichosof/PichoVox.git
Set-Location PichoVox
py -3.12 --version

.\scripts\bootstrap.ps1
$dotnet = '.\.tools\dotnet\dotnet.exe'
$cli = '.\src\PichoVox.Cli\bin\Release\net10.0-windows\PichoVox.Cli.dll'
& $dotnet restore PichoVox.sln --locked-mode
& $dotnet build PichoVox.sln -c Release --no-restore
& $dotnet $cli help
```

O [bootstrap](scripts/bootstrap.ps1) instala o SDK .NET 10 indicado em [global.json](global.json) dentro de `.tools\dotnet`. Os scripts de chamada procuram o SDK nessa pasta e a CLI compilada em `Release`. Ao reabrir o PowerShell, defina novamente `$dotnet` e `$cli` para os exemplos de CLI.

### 2. Preparar os modelos

Escolha **um** dos comandos de provisionamento conforme a máquina.

```powershell
$modelos = 'asr-small','mt-pt-en','mt-en-pt','tts-en','tts-pt'

# CPU
.\scripts\provision-models.ps1 -Models $modelos

# Ou, para usar a GPU NVIDIA com Whisper e o revisor do Nemotron
.\scripts\provision-models.ps1 -Models $modelos -Cuda
```

O script cria `.tools\inference` com Python 3.12, instala as dependências, verifica as revisões do [catálogo](models/manifest.json) e converte os dois modelos Marian para INT8. Cada pasta em `models\artifacts` recebe um `verified.json`. Espere a indicação `Ready` para cada modelo antes de continuar.

- Mesmo para uma única direção, o processo carrega os dois tradutores e as duas vozes.
- Sem `-Models`, o provisionamento inclui também Whisper Tiny e Base. Você pode instalar um deles depois com `.\scripts\provision-models.ps1 -Models asr-base`, por exemplo.
- `-Cuda` adiciona bibliotecas NVIDIA ao ambiente Python. O driver da GPU, o SDK NeMo e o modelo Nemotron são preparados à parte. O [guia de inferência](docs/inference-local.md) detalha as versões e a verificação dos artefatos.

### 3. Gerar e traduzir um exemplo

```powershell
$python = '.\.tools\inference\Scripts\python.exe'
& $python workers/inference-python/generate_live_fixtures.py
& $dotnet $cli translate-file `
  --input '.\benchmarks\local\live-fixtures\pt-long.wav' `
  --output '.\benchmarks\local\demo-en.wav' `
  --direction pt-en --model small --device cpu
```

Procure `result.status = "ok"`, confira `transcript` e `translation` no JSON e abra `benchmarks\local\demo-en.wav`. Para a volta, use `en-long.wav`, `--direction en-pt` e outro nome de saída. O programa preserva arquivos existentes.

O modo por arquivo aceita WAV PCM local mono ou estéreo, de 8 a 192 kHz, até 300 s e 128 MiB. Quando o detector não encontra fala, a resposta é `no_speech` e nenhum WAV é criado. Esse modo usa Whisper Tiny, Base ou Small. Nemotron é destinado ao fluxo ao vivo.

<a id="como-ligar-o-audio"></a>
## Como ligar o áudio

O VB-CABLE tem nomes que parecem invertidos. **O PichoVox toca em `CABLE Input` e a reunião escuta `CABLE Output`.** O outro sentido usa uma saída separada.

```mermaid
flowchart LR
    subgraph envio["Envio · português para inglês"]
        A["Microfone físico"] --> B["PichoVox · PT → EN"]
        B --> C["CABLE Input"]
        C --> D["CABLE Output"]
        D --> E["Microfone da reunião"]
    end
    subgraph retorno["Retorno · inglês para português"]
        F["Alto-falante da reunião"] --> G["Saída exclusiva"]
        G -->|WASAPI loopback| H["PichoVox · EN → PT"]
        H --> I["Seu headset"]
    end
```

1. Instale o [VB-CABLE gratuito da VB-Audio](https://vb-audio.com/Cable/) para Windows x64 com permissão de administrador e reinicie o Windows.
2. Em **Sistema → Som**, confira os padrões de mídia e de comunicação. Mantenha o headset e o microfone físico como padrão. Se a instalação tiver selecionado o cabo, restaure os padrões físicos.
3. Identifique uma saída que possa deixar exclusivamente para a reunião. Pode ser uma saída virtual já instalada ou HDMI com a reprodução acústica desligada no equipamento. `CABLE In 16ch` pertence ao mesmo cabo. Usá-lo para o retorno mistura as rotas.
4. Selecione os dispositivos explicitamente no aplicativo de videoconferência e no PichoVox.

| Onde configurar | Dispositivo | Para quê |
|---|---|---|
| Reunião → microfone | `CABLE Output (VB-Audio Virtual Cable)` | Receber a tradução em inglês |
| Reunião → alto-falante | Saída dedicada | Separar a fala remota dos sons do Windows |
| PichoVox → `Microphone` | Microfone físico, tipo `Capture` | Ouvir sua fala em português |
| PichoVox → `RemoteOutput` | A mesma saída dedicada, tipo `Render` | Capturar a reunião em inglês |
| PichoVox → `Headset` | Seu fone, tipo `Render` | Reproduzir português para você |

### Salvar os nomes dos dispositivos

```powershell
& $dotnet $cli devices
& $dotnet $cli diagnose

# Execute a cópia só na primeira configuração
if (!(Test-Path .\scripts\audio.local.psd1)) {
    Copy-Item .\scripts\audio.example.psd1 .\scripts\audio.local.psd1
}
notepad .\scripts\audio.local.psd1
```

No [arquivo de exemplo](scripts/audio.example.psd1), substitua os três valores pelos campos `Name` de `diagnose`. Salve a cópia local com os nomes completos, sem IDs nem informações de frequência. `FreeCableRender` e `FreeCableCapture` devem aparecer como `true`. O script identifica `CABLE Input` automaticamente.

`scripts\audio.local.psd1` fica fora do Git. Os parâmetros `-Microphone`, `-RemoteOutput` e `-Headset` substituem os respectivos valores da configuração para uma execução. Se houver dois dispositivos com o mesmo nome, use a CLI por ID ou dê nomes distintos a eles no Windows.

### Verificar a ligação

Com a conferência fechada e volume baixo, execute os testes abaixo. Eles enviam sinais sintéticos. Copie o ID da saída reservada de `devices` para o segundo comando.

```powershell
& $dotnet $cli probe
& $dotnet $cli probe-isolation '<ID_DA_SAIDA_RESERVADA>'
.\scripts\start-call.ps1 -Model small -Check
```

Procure `Success = true` nas provas de áudio e `CHECK OK` na preparação dos modelos e das rotas. `-Check` termina sem iniciar a captura. Uma prova de isolamento bem-sucedida ainda exige confirmar como o aplicativo da reunião escolhe os dispositivos. Veja o [roteiro do Windows](docs/windows-setup.md).

<a id="uma-direcao"></a>
### Uma direção

Sem uma segunda saída disponível, ainda dá para enviar inglês e ouvir o áudio original da reunião pelo headset. Use os **IDs** de `devices`, mantenha `CABLE Output` como microfone da conferência e substitua os dois campos abaixo.

```powershell
& $dotnet $cli live --direction pt-en --capture '<ID_MIC_FISICO>' `
  --render '<ID_CABLE_INPUT>' --model small --profile balanced --seconds 60 --standby
```

Pressione Enter em `STANDBY` para iniciar o microfone. Para verificar o envio fora de uma chamada, selecione `CABLE Output` como entrada de um gravador local e faça uma gravação curta. O arquivo fica sob controle do gravador.

## Nemotron e Rust

Este caminho habilita o reconhecimento incremental, o vocabulário por sessão e o perfil `speculative`. Comece pelo ambiente do [primeiro teste](#primeiro-teste). Para reproduzir os ensaios com GPU, escolha o provisionamento com `-Cuda` e use um driver NVIDIA compatível com o pacote do SDK.

1. Instale Rust estável para `x86_64-pc-windows-msvc`, com suporte à edição 2024, Visual Studio Build Tools com C++ para desktop e Windows SDK. Confirme `cargo --version` e `rustc -Vv`.
2. Crie as pastas de destino e obtenha os dois arquivos da tabela. Renomeie o ZIP para `cuda.zip` e mantenha-o compactado.

```powershell
New-Item -ItemType Directory -Force .\.tools\nemo, .\models\artifacts | Out-Null
```

| Arquivo do fornecedor | Salvar no projeto |
|---|---|
| [NeMo-Speech.cpp 0.3.1 para Windows x86_64 CUDA](https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/nemo-speech-0.3.1-windows-x86_64-cuda.zip) | `.tools\nemo\cuda.zip` |
| [Nemotron 3.5 ASR Streaming 0.6B em GGUF Q8_0](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/ea30d66debe3740a08b573244286791d423d6b3e/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf) | `models\artifacts\nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` |

3. Feche as sessões ativas, compile o núcleo e verifique a configuração de áudio salva na etapa de configuração dos dispositivos.

```powershell
.\scripts\build-nemo.ps1
.\scripts\start-call.ps1 -Profile speculative -Device cuda -Check
```

O [script de compilação](scripts/build-nemo.ps1) compara o SHA-256 do ZIP, do GGUF e das bibliotecas ASR com [nemotron.json](models/nemotron.json). Depois compila a DLL Rust em modo Release. Repita a compilação ao alterar o núcleo.

**Como conferir o resultado** — procure `CHECK OK` junto de `"core":"rust"` e `"device":"cuda"`. O campo `"reviewer":"whisper-small"` indica que a segunda leitura de trechos sensíveis está disponível. Se ele vier vazio, confira o modelo `asr-small`, as bibliotecas CUDA e `fallbackReason`.

## Operar uma chamada

Para entrar com tudo carregado, use **um** destes comandos depois de configurar o áudio.

```powershell
# Whisper Small, perfil padrão
.\scripts\start-call.ps1 -Standby

# Nemotron com tradução antecipada e legendas locais
.\scripts\start-call.ps1 -Profile speculative -Standby -Captions

# Nemotron com mais contexto e termos da conversa
.\scripts\start-call.ps1 -Model nemotron -Profile precision -Names 'Mariana','PichoVox' -Standby
```

Ao abrir, o programa verifica os modelos e prepara as rotas. Com Nemotron, faz ainda um ensaio por idioma usando fala sintética em memória e descarta o áudio. Quando aparecer `STANDBY`, os modelos permanecem carregados e a captura está desligada. Pressione **Enter** quando estiver pronto. `READY` indica a sessão ativa. Sem `-Standby`, a sessão começa assim que termina o preparo.

| Controle durante `call` | Efeito |
|---|---|
| **M** | Silencia as duas direções. Quando ambas estiverem mudas, reativa as duas. |
| **1** | Alterna o envio PT → EN. |
| **2** | Alterna o retorno EN → PT. |
| **Ctrl+C** | Encerra a sessão e libera os modelos. |

Silenciar limpa o áudio pendente e as previsões da rota. Antes de sair, aguarde o fim da última frase para evitar cortar a reprodução. Ao voltar a uma reunião sem PichoVox, restaure o microfone e o alto-falante físicos no aplicativo.

### Opções do iniciador

| Opção | Comportamento |
|---|---|
| `-Model small\|base\|tiny\|nemotron` | O padrão é `small`. Usar `-Profile speculative` ou `-Names` sem indicar um modelo seleciona `nemotron`. |
| `-Device auto\|cuda\|cpu` | `auto` tenta GPU e pode recorrer à CPU. Use `cuda` para exigir a GPU no reconhecimento. |
| `-Seconds 1800` | O script usa 30 min por padrão, ajustáveis de 1 a 3.600 s. A espera em `STANDBY` fica fora desse tempo. |
| `-Check` | Prepara, verifica e sai. Use separadamente de `-Standby`, que exige um console interativo. |
| `-Captions` | Mostra traduções no console. As hipóteses ainda em avaliação ficam ocultas. |
| `-NoWarmup` | Pula o ensaio adicional das rotas Nemotron. A carga e o preparo básico continuam. |
| `-Names 'Mariana','PichoVox'` | Dá mais peso aos termos nas duas direções do Nemotron. Até 32 entradas de 128 bytes UTF-8 cada. Evite dados sensíveis no histórico do terminal. |

### Escolher o perfil

| `-Profile` | Quando experimentar | Compromisso |
|---|---|---|
| `balanced` | Primeira conversa, referência para comparações | Espera um trecho estável antes de falar. É o padrão. |
| `speculative` | Conversa com respostas rápidas | Usa Nemotron e pode começar cedo. Palavras emitidas já não podem ser corrigidas. |
| `precision` | Frases que dependem de mais contexto | Aceita pausas maiores e tende a levar mais tempo. |
| `turbo` | Ensaios com frases curtas | Fecha trechos mais cedo e dispensa a revisão por Whisper no Nemotron. Pode perder detalhes. |

#### O que o perfil especulativo antecipa

Imagine que as traduções de duas leituras sucessivas sejam “Let's discuss it” e “Let's discuss the project”. A parte comum “Let's discuss” pode sair primeiro. O restante ainda depende da próxima leitura.

1. O reconhecedor incremental expõe texto parcial enquanto a pessoa fala. O tradutor Marian estima a frase e o Piper pode preparar áudio na memória.
2. A cada direção, um histórico temporário de até 256 trigramas ajuda a preparar continuações recorrentes. Um palpite estatístico sozinho nunca autoriza a reprodução.
3. Para falar antes do fechamento, a transcrição precisa crescer e duas traduções precisam concordar até um limite de palavra. O sistema retém a última palavra e tenta adiar trechos com riscos, como negações e números.
4. O tradutor mantém o início já falado ao produzir o restante. Se o reconhecimento revisar algo anterior, o núcleo procura a posição de continuação. Em caso de ambiguidade, pode omitir o final incerto para evitar repetição.

O [guia ao vivo](docs/live-setup.md) traz as janelas de cada perfil, as condições de revisão e os limites das filas.

<a id="latencia"></a>
## Latência

A métrica central é `Final[].LatencySummary.FirstOutputMs`. Ela vai do início estimado da fala de cada trecho à primeira leitura de áudio pelo dispositivo de reprodução local. A mediana (P50) indica o comportamento típico e o P95 mostra os atrasos mais altos. O transporte da reunião, a rede e o dispositivo da outra pessoa ficam fora dessa medição.

Ensaios com fala sintética, modelos já aquecidos, Nemotron em CUDA, RTX 3050 Laptop com 4 GB de VRAM, i5-11400H e 32 GB de RAM. Cada ensaio curto gerou seis trechos por sentido, medidos separadamente.

| Cenário | Perfil | P50 | P95 |
|---|---|---:|---:|
| PT → EN, curto | `balanced` | 3,01 s | 3,50 s |
| PT → EN, três repetições curtas | `speculative` | 1,48–1,51 s | 2,10–2,12 s |
| EN → PT, curto | `balanced` | 2,96 s | 3,32 s |
| EN → PT, duas repetições curtas | `speculative` | 2,66–2,68 s | 3,05–3,09 s |
| PT → EN, sessão de 198 s com 78 trechos | `speculative` | 2,06 s | 3,02 s |

Na sessão mais longa, a fila concluiu as 127 partes enviadas. O ganho no teste curto de português foi maior que no retorno em inglês. **As metas de P50 ≤ 1,5 s e P95 ≤ 3 s ainda precisam de validação em conversas reais e prolongadas.** Consulte [metodologia e resultados](docs/latency.md) antes de comparar máquinas.

### O que observar no JSON final

- `SourceUnits` conta os trechos de origem. `EarlyChunks` e `ReusedPredictions` mostram quantas partes saíram cedo e quantas aproveitaram áudio preparado.
- `FromSpeechStartMs` inclui as continuações. Para comparar o tempo até começar a ouvir, use `FirstOutputMs`.
- `PlaybackWaitMs` alto sugere que a voz pronta ficou esperando outra parte terminar. As etapas podem se sobrepor, por isso a soma de seus tempos não representa a latência percebida.
- `AsrRealignments` registra retomadas após uma revisão do reconhecimento. `AsrSkippedTails` acima de zero sinaliza possível perda de palavras. Verifique também descartes e `Error` antes de concluir que um perfil foi melhor.

<a id="diagnostico"></a>
## Diagnóstico

| Sintoma | O que verificar |
|---|---|
| O script pede os dispositivos ou acusa nome ambíguo | Rode `devices` e `diagnose` de novo. Corrija os nomes em `scripts\audio.local.psd1`, inclusive após mudar a porta USB. |
| A reunião não recebe minha tradução | Confira `CABLE Output` como microfone da reunião, o mute do envio e a permissão de microfone para aplicativos de desktop. Com a chamada fechada, teste `probe`. |
| Escuto eco, o original ou notificações traduzidas | Verifique se a reunião usa exclusivamente `RemoteOutput`. Desative a reprodução acústica dessa saída e o monitoramento “Escutar este dispositivo”. Repita `probe-isolation`. |
| Aparece `Loopback input must be a dedicated endpoint` | Mova as saídas padrão de mídia e comunicação do Windows para o headset. Use outra saída para a reunião. |
| A primeira abertura demora | Acompanhe as mensagens de carga e aquecimento. Faça `-Check` com o mesmo perfil e, para a reunião, abra com `-Standby` antecipadamente. |
| Modelo ausente, revisão ou hash incorreto | Refaça o provisionamento do ID afetado. Para NeMo confira o ZIP x86_64, o GGUF Q8_0 e execute `build-nemo.ps1`. Preserve as verificações de integridade. |
| A GPU não foi usada ou a sessão acumula atraso | Confira `device` e `fallbackReason` com `-Check`. Teste `-Device cuda` para ver a falha do reconhecimento. Com CPU, compare um Whisper menor já provisionado. |
| Houve cortes, repetição ou erro em nomes e valores | Verifique os contadores de revisão e descarte. Compare `balanced` com `precision`, use `-Names` com Nemotron e confirme informações críticas verbalmente. |

## Privacidade e limites

- A instalação baixa dependências. Na tradução, o processo de inferência usa modelos locais, ativa o modo offline das bibliotecas e bloqueia operações de rede do Python. A chamada continua sujeita à transmissão e às configurações do aplicativo de reunião.
- O fluxo ao vivo mantém áudio e previsões em memória. `-Captions` exibe texto no terminal. O modo por arquivo imprime transcrição e tradução e cria o WAV solicitado. Benchmarks podem gerar relatórios locais.
- `route --bypass` encaminha o áudio **original**. Reserve esse comando para testes controlados e com a reunião fechada. Informe os participantes antes de processar a conversa.
- O repositório contém código, testes, configurações de exemplo, versões e hashes. Modelos, SDKs locais, gravações, perfis de voz e dados de diagnóstico ficam no computador. Consulte as licenças dos modelos e das vozes nas fontes indicadas em [manifest.json](models/manifest.json) e nos arquivos `MODEL_CARD`.
- A versão atual usa as vozes Piper `en_US-joe-medium` e `pt_BR-cadu-medium`. Voz personalizada e interface gráfica ainda estão em desenvolvimento. A compatibilidade e o isolamento precisam ser validados em cada aplicativo de conferência.

## Desenvolvimento

| Componente | Responsabilidade |
|---|---|
| [CLI .NET](src/PichoVox.Cli) | Inicialização, seleção das rotas, controles, protocolo do worker e métricas |
| [Áudio para Windows](src/PichoVox.Audio.Windows) | Captura WASAPI, loopback, conversão para PCM16 mono a 16 kHz, reprodução e provas de transporte |
| [Contratos .NET](src/PichoVox.Core) | Formatos, buffers de áudio e contratos de processamento |
| [Núcleo Rust](workers/pichovox-core) | Integração com NeMo-Speech.cpp via ABI C, hipóteses incrementais, segmentação e recuperação de revisões |
| [Inferência Python](workers/inference-python) | Silero para detectar fala, Whisper ou integração com Rust para reconhecimento, Marian com CTranslate2 para tradução e Piper para síntese |
| [Testes](tests) | Áudio, protocolo, tradução antecipada, correções de reconhecimento e ensaios sintéticos |

Um processo Python persistente atende à chamada. A CLI troca cabeçalhos JSON e áudio PCM binário pelos canais do subprocesso. Não é necessário iniciar servidor HTTP. Veja a [arquitetura](docs/architecture.md) e as decisões sobre [um único cabo](docs/adr/001-single-free-cable.md), [comunicação entre processos](docs/adr/002-local-inference.md) e [privacidade](docs/adr/003-privacy.md).

### Executar os testes

Depois de compilar a solução, preparar o Python e instalar o Rust, execute na raiz do repositório.

```powershell
& .\.tools\dotnet\dotnet.exe test PichoVox.sln -c Release --no-build
cargo fmt --manifest-path workers/pichovox-core/Cargo.toml --check
cargo clippy --manifest-path workers/pichovox-core/Cargo.toml --all-targets --locked --offline -- -D warnings
cargo test --manifest-path workers/pichovox-core/Cargo.toml --locked --offline
& .\.tools\inference\Scripts\python.exe -m pytest tests/inference -q
```

A [integração contínua](.github/workflows/ci.yml) compila e testa em Windows sem precisar de microfone, GPU ou pesos dos modelos. Os testes CUDA são opcionais e usam WAVs sintéticos. Para habilitá-los ou fazer uma prova de áudio bidirecional, siga o [plano de testes](docs/test-plan.md).
