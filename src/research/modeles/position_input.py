"""Validation of the exact requested snapshot for the Streamlit interface."""
import io
import chess
import chess.pgn

def parse_position(text, kind, full_moves):
    horizon=2*full_moves
    if kind=='FEN':
        board=chess.Board(text.strip())
        if not board.is_valid(): raise ValueError('FEN illégale ou incohérente.')
        if board.ply()!=horizon: raise ValueError(f'Le compteur FEN doit indiquer une position après {full_moves} coups complets, aux Blancs de jouer.')
    else:
        game=chess.pgn.read_game(io.StringIO(text))
        if game is None or game.errors: raise ValueError('PGN vide ou illégal.')
        if game.headers.get('Variant','Standard')!='Standard' or game.headers.get('SetUp')=='1':
            raise ValueError('Utilisez une partie standard démarrant de la position initiale.')
        moves=list(game.mainline_moves())
        if len(moves)<horizon: raise ValueError(f'Le PGN contient moins de {full_moves} coups complets.')
        if len(moves)==horizon and game.headers.get('Result','*')!='*':
            raise ValueError('La partie est terminée à cet horizon.')
        board=game.board()
        for move in moves[:horizon]: board.push(move)
    if board.is_game_over(): raise ValueError('La partie est déjà terminée dans cette position.')
    return board
