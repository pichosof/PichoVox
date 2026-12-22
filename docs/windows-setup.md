# Configuração no Windows 11

## VB-CABLE

Instale o pacote x64 oficial de [VB-Audio](https://vb-audio.com/Cable/) separadamente. A instalação exige administrador e o fornecedor solicita reinicialização para finalizar. O download gratuito disponibiliza um cabo virtual independente.

- O endpoint de reprodução é `CABLE Input (VB-Audio Virtual Cable)`.
- O endpoint de gravação é `CABLE Output (VB-Audio Virtual Cable)`.
- `CABLE In 16ch` pertence ao mesmo cabo, portanto deve ficar fora da segunda rota.

Verifique o diagnóstico após a reinicialização. Caso o Windows tenha selecionado o cabo como dispositivo padrão, escolha novamente seu headset e microfone físico em Configurações → Sistema → Som. Selecione o cabo diretamente na videoconferência para manter outros sons do Windows fora do percurso.

## Teste de saída com a voz original

**Atenção** — `--bypass` encaminha o áudio original imediatamente. Faça o teste com a conferência fechada. Os comandos abaixo são argumentos da CLI compilada, conforme os [exemplos de uso](../README.md#primeiro-teste).

1. Feche os aplicativos que possam encaminhar áudio ao cabo.
2. Execute `probe` e confirme que o sinal sintético é detectado.
3. Liste os endpoints para copiar os IDs do microfone real e CABLE Input.
4. Inicie `route --capture <ID_MIC> --render <ID_CABLE_INPUT> --bypass`.
5. Em outro terminal, execute `cable-meter 5` e fale no microfone durante a medição. Confirme um pico detectável.
6. Encerre com Ctrl+C. Para verificar a voz traduzida, faça o [teste em uma direção](../README.md#uma-direcao) com um gravador local.

## Entrada alternativa com um único cabo

1. Escolha um endpoint de reprodução independente do headset e do VB-CABLE, disponível na máquina (por exemplo, HDMI).
2. Reserve esse endpoint ao aplicativo de videoconferência. Desative o som acústico fisicamente, se houver um alto-falante ligado a ele.
3. Configure a saída de áudio da conferência para o endpoint reservado.
4. Execute `route --capture <ID_ENDPOINT_RESERVADO> --render <ID_HEADSET> --loopback --bypass`.

Essa captura por endpoint inclui todo áudio direcionado àquele endpoint. É necessário verificar o isolamento, inclusive com as duas rotas funcionando. O comando bloqueia o uso do mesmo endpoint para captura loopback e reprodução.

Uma saída virtual já instalada, como Steam Streaming Speakers, também pode servir se passar nos testes. Use `devices` para copiar o ID e `probe-isolation <ID>` para verificar o isolamento antes de selecionar a saída na reunião. Mantenha o headset como padrão do Windows.

Evite roteamento acústico que permita ao microfone recapturar o áudio remoto. A validação com o headset físico e as aplicações de conferência continua sendo uma etapa do laboratório.
