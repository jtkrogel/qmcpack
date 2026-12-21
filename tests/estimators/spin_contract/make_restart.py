#!/usr/bin/python3
import argparse,copy
from pathlib import Path
import xml.etree.ElementTree as E
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--ranks',type=int,default=1);p.add_argument('--blocks',type=int,default=64);a=p.parse_args();r=E.parse(a.directory/'input.xml').getroot();r.find('project').set('series','3');q=copy.deepcopy(r.findall('qmc')[1])
for node in list(r.findall('qmc')):r.remove(node)
for key,value in [('blocks',str(a.blocks)),('warmupsteps','0')]:
 node=q.find("parameter[@name='"+key+"']")
 if node is None:node=E.SubElement(q,'parameter',name=key)
 node.text=value
E.SubElement(r,'mcwalkerset',fileroot='spinor_ci.s001',node='-1',nprocs=str(a.ranks),version='0 4',collected='yes');r.append(q);E.indent(r);E.ElementTree(r).write(a.directory/'restart.xml')
