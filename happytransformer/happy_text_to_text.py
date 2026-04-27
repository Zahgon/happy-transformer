from dataclasses import dataclass
from typing import Union

from datasets import Dataset
from transformers import AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Text2TextGenerationPipeline

from happytransformer.adaptors import get_adaptor
from happytransformer.args import TTEvalArgs, TTTestArgs, TTTrainArgs
from happytransformer.fine_tuning_util import EvalResult
from happytransformer.happy_transformer import HappyTransformer

@dataclass
class TextToTextResult:
    text: str

@dataclass
class TTSettings:
    min_length: int = 10
    max_length: int = 50
    do_sample: bool = False
    early_stopping: bool = False
    num_beams: int = 1
    temperature: float = 1
    top_k: int = 50
    no_repeat_ngram_size: int = 0
    top_p: float = 1


class HappyTextToText(HappyTransformer):
    """
    A user facing class for text to text generation
    """
    def __init__(self, model_type: str = "T5", model_name: str = "t5-small", load_path: str = "", use_auth_token: Union[bool, str] = None,  trust_remote_code: bool =False):

        self.adaptor = get_adaptor(model_type)
        model_class = AutoModelForSeq2SeqLM

        super().__init__(model_type, model_name, model_class, use_auth_token=use_auth_token, load_path=load_path, trust_remote_code=trust_remote_code)

        self._pipeline_class = Text2TextGenerationPipeline

        self._data_collator = DataCollatorForSeq2Seq(self.tokenizer, model=self.model)
        self._t_data_file_type = ["csv"]
        self._type = "tt"


    def __assert_default_text_is_val(self, text):
        pass


    def generate_text(self, text: str,
                      args: TTSettings = TTSettings()) -> TextToTextResult:

        pass

    def train(self, input_filepath, args: TTTrainArgs=TTTrainArgs(),  eval_filepath: str = ""):
        super(HappyTextToText, self).train(input_filepath, args, eval_filepath)

    def eval(self, input_filepath, args=TTEvalArgs()) -> EvalResult:
        return super(HappyTextToText, self).eval(input_filepath, args)

    def test(self, input_filepath, args=TTTestArgs):
        raise NotImplementedError("test() is currently not available")


    def _tok_function(self, raw_dataset, args: Union[TTTrainArgs, TTEvalArgs], file_type: str) -> Dataset:

        if not args.max_input_length:
            max_input_length = self.tokenizer.model_max_length
        else:
            max_input_length = args.max_input_length

        if not args.max_output_length:
            max_output_length =  self.tokenizer.model_max_length
        else:
            max_output_length = args.max_output_length

        def __preprocess_function(examples):
            pass

        tok_dataset = raw_dataset.map(
            __preprocess_function,
            batched=True,
            remove_columns=["input", "target"],
        )

        return tok_dataset