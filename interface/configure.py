from pathlib import Path
class GameDirectory():
    def __init__(self) -> None:
        self.APP_ROOT=Path(__file__).parents[1]
        self.MEMORY_DIR = self.APP_ROOT/"memory"
        self.MEMORY_DIR.mkdir(parents=True,exist_ok=True)
        self.DATA_DIR = self.MEMORY_DIR/'data'
        self.DATA_DIR.mkdir(parents=True,exist_ok=True)
        self.ELEMENTS_DIR=self.MEMORY_DIR/'elements'
        self.ELEMENTS_DIR.mkdir(parents=True,exist_ok=True)
        GAME=0
        GAME_DIR=self.DATA_DIR/f"GAME_{GAME}"
        try:
            GAME_DIR.mkdir(parents=True,exist_ok=False)
        except FileExistsError:
            # pdb.set_
            DIR = GAME_DIR
            while DIR.exists():
                GAME+=1
                GAME_DIR=self.DATA_DIR/f"GAME_{GAME}"
                if not GAME_DIR.exists():
                    GAME_DIR.mkdir(parents=True,exist_ok=True)
                    break
        self.GAME=f"GAME_{GAME}"
        self.GAME_DIR=self.DATA_DIR/self.GAME