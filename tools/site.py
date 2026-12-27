"""Serve only the viewer and its runtime resources on a loopback interface."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import PurePosixPath
import shutil
from urllib.parse import unquote, urlsplit
from .settings import ROOT, checked_path, configure

PAGES={'current.html','current.css','forecast.html','forecast.css','studies/forecast.json','index.html','studio.css','story.html','story.css','compare.html','compare.css','portrait.html','portrait.css'}
ALLOWED={'assets':{'.wasm','.mesh','.json','.bin','.webp','.jpg','.png'},'config':{'.json'},
         'vendor':{'.js','.txt'},'src':{'.mjs'},'stories':{'.json'},
         'examples':{'.mjs','.html','.css'},'media':{'.webp','.png','.jpg','.mp4','.gif'}}
TYPES={'.mjs':'text/javascript','.js':'text/javascript','.wasm':'application/wasm'}


def public_path(target,internal=False):
    relative=unquote(urlsplit(target).path).lstrip('/') or 'index.html'
    path=PurePosixPath(relative)
    if not path.parts or any(s.startswith('.') for s in path.parts):
        raise ValueError('Private path')
    if relative not in PAGES and path.suffix not in ALLOWED.get(path.parts[0],set()):
        if not internal or relative not in {'tools/frames.html','tools/compare.html','tools/compare.mjs','tools/closeups.mjs'}:
            raise ValueError('Unsupported file')
    file=checked_path(ROOT,relative)
    if file!=ROOT/path or not file.is_file():
        raise ValueError('No local asset')
    return file,TYPES.get(path.suffix,mimetypes.guess_type(relative)[0] or 'application/octet-stream')


class Viewer(BaseHTTPRequestHandler):
    def do_GET(self):
        self.output(True)

    def do_HEAD(self):
        self.output(False)

    def output(self,include):
        host=self.headers.get('Host','').split(':')[0].casefold()
        if host not in ('127.0.0.1','localhost'):
            self.send_error(400)
            return
        try:
            file,mime=public_path(self.path)
            with file.open('rb') as stream:
                self.send_response(200)
                self.send_header('Content-Type',mime)
                self.send_header('Content-Length',str(file.stat().st_size))
                self.send_header('Cache-Control','no-store')
                self.send_header('X-Content-Type-Options','nosniff')
                self.end_headers()
                if include:
                    shutil.copyfileobj(stream,self.wfile)
        except (ValueError,FileNotFoundError):
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=configure('exports')[1]['exports']['local']['port'])
    args=parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Viewer) as server:
        print(f'Open http://127.0.0.1:{server.server_port}/',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
