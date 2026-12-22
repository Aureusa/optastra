"""An experiment as data: every component knows the name and options it was
built from, so a model or task can be written to YAML, compared, and built
again -- the "configuration change, not code change" goal of the README.

`fit()` does this for you: it writes `run.yaml` next to the checkpoints, and
`load_run(output_dir)` rebuilds the trained model from it (see example 05).

Run with:
    python examples/03_components_to_yaml.py
"""
import yaml

from optastra import Architecture, Task, build_sequential_model, config_from_plain, config_to_plain


def main() -> None:
    # A component is written as "name", or {"name": ..., option: value}. Python and YAML look the same.
    model = build_sequential_model(
        {"name": "resnet18", "in_channels": 5}, "global_avg_pool", {"name": "vanilla_classification_head", "num_classes": 3})
    print("--- what the model was built from: only what differs from the defaults ---")
    text = yaml.safe_dump(config_to_plain(model.component_ref), sort_keys=False)
    print(text)

    again = Architecture.create(config_from_plain(yaml.safe_load(text)))
    print(f"rebuilt from YAML: {type(again).__name__}, same configuration: {again.component_ref == model.component_ref}\n")

    # Options go on top of a preset. Without a name, the preset's own component is kept.
    detector = Architecture.create("faster_rcnn_r18_fpn", num_classes=2, region_extractor={"output_size": 14})
    extractor = detector.cfg.region_extractor
    print(f"region extractor: {extractor.name} {extractor.overrides}\n")

    print("--- the same, with every default filled in ---")
    task = Task.create("classification_task", label_smoothing=0.1)
    print(yaml.safe_dump(task.component_ref.resolve_config(Task), sort_keys=False))

    try:
        build_sequential_model({"name": "resnet18", "in_chanels": 5}, "global_avg_pool", "vanilla_classification_head")
    except TypeError as error:
        print(f"a typo: {error}")


if __name__ == "__main__":
    main()
