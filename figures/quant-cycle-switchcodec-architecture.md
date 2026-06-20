# Quant CycleSwitch Tokenizer Architecture

This Mermaid diagram summarizes the tokenizer-only structure and data flow in `./quant/`. It focuses on `CycleFeatureExtractor`, `CycleRouter`, `FSQ`, `ResidualFSQExpertBank`, composite-token packing, and the tokenizer training / token export entry points. The diagram ends at the composite-token output and keeps the scope limited to tokenizer internals.

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 32, "rankSpacing": 50}}}%%
flowchart TB
    %% Tokenizer-only diagram for ./quant/.
    %% Generated from quant/models/cycle_switchcodec.py, quant/fsq.py,
    %% quant/train.py, and quant/inference.py.

    subgraph input_group["1. Input and batch construction"]
        direction LR
        iq["I/Q sequence<br/>B x 2L"]
        dataset["Dataset / SequenceDataset"]
        loader["DataLoader"]
        batch["train or validation batch<br/>batch.to(device)"]
        iq --> dataset --> loader --> batch
    end

    subgraph tokenizer_group["2. CycleSwitch Tokenizer"]
        direction TB
        x["Input x<br/>B x 2L"]
        split{{"same x enters<br/>two branches"}}

        subgraph feature_group["cycle feature branch"]
            direction LR
            feature["CycleFeatureExtractor"]
            complex["I/Q to complex token blocks"]
            stats["Cycle features<br/>B x T x 5"]
            feature --> complex --> stats
        end

        subgraph encoder_group["neural encoder branch"]
            direction LR
            down["DownSampler"]
            rearrange_z["rearrange<br/>B x C x T to B x T x C"]
            z["Latent z<br/>B x T x d"]
            down --> rearrange_z --> z
        end

        subgraph quant_group["routed FSQ residual quantization"]
            direction TB
            router["CycleRouter<br/>concat(z, features)"]
            probs["Expert probs<br/>train sample / encode argmax"]
            shared["Shared FSQ<br/>base quantizer"]
            base["Base + residual<br/>base_idx, z - base"]
            bank["ResidualFSQExpertBank<br/>K residual FSQ experts"]
            zq["Quantized latent zq<br/>base + residual_q"]
            pack["Pack composite token<br/>expert, residual, base"]
            token["Composite tokens<br/>Tokenizer output: B x T"]

            stats --> router
            z --> router
            router --> probs
            z --> shared --> base
            z --> base
            base --> bank
            probs --> bank
            bank --> zq
            base --> zq
            probs --> pack
            base --> pack
            bank --> pack
            pack --> token
        end

        x --> split
        split --> feature
        split --> down
    end

    subgraph script_group["3. Training and token export entry points"]
        direction TB
        train_py["quant/train.py"]
        train_step["model(batch)<br/>tokenizer training"]
        losses["Loss signals<br/>codec objective + aux"]
        update["backward, optimizer step,<br/>optional EMA"]
        ckpt["checkpoint<br/>best / final"]

        infer_py["quant/inference.py"]
        export["encode(x)<br/>token export"]

        train_py --> train_step --> losses --> update --> ckpt
        ckpt --> infer_py --> export
    end

    batch --> x
    export -. "token CSV / IDs" .-> token

    classDef input fill:#D1FAE5,stroke:#10B981,stroke-width:1.5px,color:#064E3B;
    classDef encode fill:#DBEAFE,stroke:#2563EB,stroke-width:1.5px,color:#1E3A8A;
    classDef quant fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.5px,color:#3B0764;
    classDef script fill:#F3F4F6,stroke:#4B5563,stroke-width:1.2px,color:#111827;

    class iq,dataset,loader,batch,x input;
    class split,feature,complex,stats,down,rearrange_z,z encode;
    class router,probs,shared,base,bank,zq,pack,token quant;
    class train_py,train_step,losses,update,ckpt,infer_py,export script;
```
