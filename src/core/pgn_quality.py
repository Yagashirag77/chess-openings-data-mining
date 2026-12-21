"""PGN parsing with explicit movetext termination, not just a Result header."""
import chess.pgn

class CompleteGameBuilder(chess.pgn.GameBuilder):
    def begin_game(self):
        super().begin_game()
        self.movetext_result=None

    def visit_result(self, result):
        self.movetext_result=result
        return super().visit_result(result)

    def result(self):
        game=super().result()
        game.movetext_result=self.movetext_result
        return game

def complete_game(game):
    marker=getattr(game,'movetext_result',None)
    return bool(not game.errors and game.variations and marker in ('1-0','0-1','1/2-1/2') and marker==game.headers.get('Result'))
