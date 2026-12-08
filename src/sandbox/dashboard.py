"""Read-only researcher view. Bind to loopback; no arbitrary file/API access."""
import json
import statistics
from collections import Counter
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from sandbox.events import Store

def snapshot(run_dir):
    store=Store(Path(run_dir)/'sandbox.db');events=store.events()
    manifest=next(e['payload'] for e in events if e['kind']=='manifest')
    agents=[e['payload'] for e in events if e['kind']=='agent_profile']
    graph=[e for e in events if e['kind']=='graph_version']
    posts=[e['payload'] for e in events if e['kind'] in {'post_created','historical_post'}]
    scores=[e['payload']['stance'] for e in events if e['kind']=='score']
    metrics={'scored_posts':len(scores),'stance_direction_counts':dict(Counter('negative' if s<0 else 'positive' if s>0 else 'neutral' for s in scores)),
             'mean_absolute_stance':statistics.mean(abs(s) for s in scores) if scores else None,
             'conformity':'NOT ESTIMATED','network_polarization':'NOT ESTIMATED',
             'engagement_actions':sum(e['kind']=='reaction' for e in events),
             'graph_changes':sum(e['kind']=='edge_changed' for e in events)}
    return {'access':'RESEARCHER VIEW; never delivered to agents','manifest':manifest,'agents':agents,'edges':graph[-1]['payload']['edges'] if graph else [],
            'posts':posts,'metrics':metrics,'event_count':len(events),'events':events[-100:]}

def handler(run_dir):
    directory=Path(run_dir).resolve()
    class ReadOnly(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def respond(self,code,data,content_type='application/json; charset=utf-8'):
            self.send_response(code);self.send_header('Content-Type',content_type)
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            route=urlparse(self.path)
            try:
                if route.path=='/':return self.respond(200,(Path(__file__).parent/'dashboard.html').read_bytes(),'text/html; charset=utf-8')
                if route.path=='/api/state':return self.respond(200,json.dumps(snapshot(directory),ensure_ascii=False).encode())
                if route.path=='/api/events':
                    query=parse_qs(route.query);after=int(query.get('after',['0'])[0]);limit=int(query.get('limit',['100'])[0])
                    if after<0 or not 1<=limit<=1000:raise ValueError('Invalid pagination')
                    events=[e for e in Store(directory/'sandbox.db').events() if e['seq']>after][:limit]
                    return self.respond(200,json.dumps(events,ensure_ascii=False).encode())
                self.respond(404,b'{"error":"not found"}')
            except (ValueError,KeyError) as e:self.respond(400,json.dumps({'error':str(e)}).encode())
        def do_POST(self):self.respond(405,b'{"error":"read-only dashboard"}')
        do_PUT=do_POST;do_DELETE=do_POST;do_PATCH=do_POST
    return ReadOnly

def serve(run_dir,port=8765):
    snapshot(run_dir)
    server=HTTPServer(('127.0.0.1',port),handler(run_dir))
    print(f'Read-only researcher dashboard: http://127.0.0.1:{server.server_port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
