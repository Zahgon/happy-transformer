from .adaptor import Adaptor

class RobertaAdaptor(Adaptor):

    @staticmethod
    def preprocess_mask_text(text: str) -> str:
        pass

    @staticmethod
    def postprocess_mask_prediction_token(text):
        pass

class AlbertAdaptor(Adaptor):
    @staticmethod
    def postprocess_mask_prediction_token(text):
        pass
