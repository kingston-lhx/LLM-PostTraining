from dataclasses import dataclass
import torch


@dataclass
class SFTDataCollator:
    tokenizer: object
    pad_to_multiple_of: int = 8

    def __call__(self, features):
        max_length = max(
            len(x["input_ids"]) for x in features
        )

        multiple = self.pad_to_multiple_of

        max_length = (
            (max_length + multiple - 1)
            // multiple * multiple
        )

        input_ids = []
        attention_mask = []
        labels = []

        for feature in features:
            pad_length = (
                max_length - len(feature["input_ids"])
            )

            input_ids.append(
                feature["input_ids"]
                + [self.tokenizer.pad_token_id] * pad_length
            )

            attention_mask.append(
                feature["attention_mask"]
                + [0] * pad_length
            )

            labels.append(
                feature["labels"]
                + [-100] * pad_length
            )

        return {
            "input_ids": torch.tensor(
                input_ids, dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_mask, dtype=torch.long
            ),
            "labels": torch.tensor(
                labels, dtype=torch.long
            )
        }
