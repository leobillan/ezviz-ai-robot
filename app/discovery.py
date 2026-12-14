from __future__ import annotations

import concurrent.futures
import ipaddress
import socket
import xml.etree.ElementTree as ET
from typing import Dict, List


def _local_ipv4() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "192.168.1.100"
    finally:
        s.close()


def _ws_discovery(timeout: float = 1.5) -> Dict[str, str]:
    """ONVIF WS-Discovery multicast probe on 239.255.255.250:3702."""
    probe = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<Envelope xmlns:tds="http://www.onvif.org/ver10/device/wsdl" xmlns="http://www.w3.org/2003/05/soap-envelope">'
        '<Header><MessageID xmlns="http://schemas.xmlsoap.org/ws/2004/08/addressing">uuid:ezviz-probe-1</MessageID>'
        '<To xmlns="http://schemas.xmlsoap.org/ws/2004/08/addressing">urn:schemas-xmlsoap-org:ws:2005:04:discovery</To>'
        '<Action xmlns="http://schemas.xmlsoap.org/ws/2004/08/addressing">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</Action></Header>'
        '<Body><Probe xmlns="http://schemas.xmlsoap.org/ws/2005/04/discovery"><Types>tds:Device</Types></Probe></Body></Envelope>'
    ).encode("utf-8")

    found: Dict[str, str] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.settimeout(timeout)
    try:
        sock.sendto(probe, ("239.255.255.250", 3702))
        while True:
            try:
                data, addr = sock.recvfrom(4096)
                ip = addr[0]
                label = "ONVIF Camera"
                try:
                    root = ET.fromstring(data.decode("utf-8", errors="ignore"))
                    txt = ET.tostring(root, encoding="unicode")
                    if "ezviz" in txt.lower() or "hikvision" in txt.lower():
                        label = "EZVIZ / Hikvision ONVIF"
                except Exception:
                    pass
                found[ip] = label
            except socket.timeout:
                break
    except Exception:
        pass
    finally:
        sock.close()
    return found


def _check_port(ip: str, port: int, timeout: float = 0.25) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        return s.connect_ex((ip, port)) == 0
    except Exception:
        return False
    finally:
        s.close()


def discover_cameras() -> List[Dict]:
    """Scans local /24 subnet + ONVIF WS-Discovery for RTSP/ONVIF cameras."""
    onvif_hits = _ws_discovery(1.3)
    local_ip = _local_ipv4()
    net = ipaddress.ip_network(f"{local_ip}/24", strict=False)

    results: Dict[str, Dict] = {}

    def _probe_host(ip_str: str):
        has_rtsp = _check_port(ip_str, 554)
        has_8000 = _check_port(ip_str, 8000)
        has_80 = _check_port(ip_str, 80) if (has_rtsp or ip_str in onvif_hits) else False
        if has_rtsp or ip_str in onvif_hits:
            return {
                "ip": ip_str,
                "label": onvif_hits.get(ip_str, "RTSP Camera"),
                "rtsp_port": 554 if has_rtsp else 554,
                "onvif_port": 8000 if has_8000 else (80 if has_80 else 8000),
                "ports": [p for p, ok in ((554, has_rtsp), (8000, has_8000), (80, has_80)) if ok],
            }
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
        for res in ex.map(_probe_host, [str(h) for h in net.hosts()]):
            if res:
                results[res["ip"]] = res

    return sorted(results.values(), key=lambda x: (0 if "EZVIZ" in x["label"] else 1, x["ip"]))
