// SwarmRaft's inform phase on a Wi-Fi network.
//
// The drones stand still at the positions given in --pos (the notebook takes
// them from sim/, so ns-3 and the Python simulations use the same swarm). The
// network is 802.11a in ad hoc mode, single hop, UDP over IPv4. At the start of
// every step, every drone except the leader sends one report to the leader.
// One CSV row per (step, sender): did the report arrive, and how late.
//
// The leader is an input: this program measures a leader, it does not choose one.
//
// Command-line contract of the template:
//   --outFile=<path>   where the CSV is written
//   --RngRun=<k>       ns-3 random stream (Wi-Fi back-off)
//
// Example:
//   swarmnet --pos="0,0,0;50,0,0;0,50,0" --leader=0 --RngRun=1 --outFile=out.csv

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagation-module.h"
#include "ns3/wifi-module.h"

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

using namespace ns3;

namespace
{

const uint16_t PORT = 9000;
const double START_S = 1.0; // first step; leaves time for the Wi-Fi devices to start

// "x,y,z;x,y,z;..." -> positions. Aborts on anything else.
std::vector<Vector>
ParsePositions(const std::string& text)
{
    std::vector<Vector> pos;
    std::stringstream drones(text);
    std::string drone;
    while (std::getline(drones, drone, ';'))
    {
        std::stringstream xyz(drone);
        double v[3];
        char comma[2];
        bool ok = static_cast<bool>(xyz >> v[0] >> comma[0] >> v[1] >> comma[1] >> v[2]) &&
                  comma[0] == ',' && comma[1] == ',' && (xyz >> std::ws).eof() &&
                  std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
        NS_ABORT_MSG_IF(!ok, "--pos: cannot read drone '" << drone << "', expected x,y,z");
        pos.emplace_back(v[0], v[1], v[2]);
    }
    return pos;
}

// (step, sender) -> delay of the first copy that reached the leader [ms]
std::map<std::pair<uint32_t, uint32_t>, double> g_arrivals;
std::map<Ipv4Address, uint32_t> g_droneOf;

void
OnReport(Ptr<const Packet> packet, const Address& from, const Address& /* to */)
{
    SeqTsHeader header;
    packet->Copy()->RemoveHeader(header);
    uint32_t src = g_droneOf.at(InetSocketAddress::ConvertFrom(from).GetIpv4());
    auto key = std::make_pair(header.GetSeq(), src);
    double delayMs = (Simulator::Now() - header.GetTs()).GetSeconds() * 1e3;
    g_arrivals.emplace(key, delayMs); // emplace keeps the first copy
}

} // namespace

int
main(int argc, char* argv[])
{
    std::string posText;
    int64_t leader = 0;
    uint32_t steps = 50;
    double stepMs = 200.0;
    double collectMs = 50.0;
    uint32_t reportBytes = 300;
    std::string wifiMode = "OfdmRate6Mbps";
    double txPowerDbm = 16.0;
    double pathLossExp = 2.0;
    std::string outFile = "swarmnet.csv";

    CommandLine cmd(__FILE__);
    cmd.AddValue("pos", "Drone positions in metres: x,y,z;x,y,z;...", posText);
    cmd.AddValue("leader", "Drone that receives the reports", leader);
    cmd.AddValue("steps", "Number of SwarmRaft steps", steps);
    cmd.AddValue("stepMs", "Time between steps [ms]", stepMs);
    cmd.AddValue("collectMs", "The leader decides this long after the step starts [ms]", collectMs);
    cmd.AddValue("reportBytes", "UDP payload of one report [bytes]", reportBytes);
    cmd.AddValue("wifiMode", "802.11a data and control rate", wifiMode);
    cmd.AddValue("txPowerDbm", "Transmit power [dBm]", txPowerDbm);
    cmd.AddValue("pathLossExp", "Exponent of the log-distance path loss (2 = free space)", pathLossExp);
    cmd.AddValue("outFile", "Output CSV file", outFile);
    cmd.Parse(argc, argv);

    std::vector<Vector> pos = ParsePositions(posText);
    const uint32_t n = pos.size();
    NS_ABORT_MSG_IF(n < 2, "--pos needs at least 2 drones");
    NS_ABORT_MSG_IF(leader < 0 || leader >= static_cast<int64_t>(n), "--leader must be in 0.." << n - 1);
    const uint32_t lead = static_cast<uint32_t>(leader);
    NS_ABORT_MSG_IF(steps < 1, "--steps must be >= 1");
    NS_ABORT_MSG_IF(!(stepMs > 0 && collectMs > 0 && collectMs < stepMs),
                    "need 0 < collectMs < stepMs");
    // 12 bytes: SeqTsHeader (step, send time); 1472: one UDP packet on a 1500-byte MTU
    NS_ABORT_MSG_IF(reportBytes < 12 || reportBytes > 1472, "--reportBytes must be in 12..1472");

    NodeContainer nodes;
    nodes.Create(n);

    MobilityHelper mobility;
    Ptr<ListPositionAllocator> alloc = CreateObject<ListPositionAllocator>();
    for (const Vector& p : pos)
    {
        alloc->Add(p);
    }
    mobility.SetPositionAllocator(alloc);
    mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mobility.Install(nodes);

    // 802.11a (5 GHz), ad hoc, one fixed rate. LogDistance's default reference
    // loss (46.68 dB at 1 m) is the free-space value at 5.15 GHz.
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211a);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager", "DataMode", StringValue(wifiMode),
                                 "ControlMode", StringValue(wifiMode));
    YansWifiChannelHelper channel;
    channel.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
    channel.AddPropagationLoss("ns3::LogDistancePropagationLossModel", "Exponent",
                               DoubleValue(pathLossExp));
    YansWifiPhyHelper phy;
    phy.SetChannel(channel.Create());
    phy.Set("TxPowerStart", DoubleValue(txPowerDbm));
    phy.Set("TxPowerEnd", DoubleValue(txPowerDbm));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");
    NetDeviceContainer devices = wifi.Install(phy, mac, nodes);

    InternetStackHelper stack;
    stack.Install(nodes);
    Ipv4AddressHelper address;
    address.SetBase("10.1.0.0", "255.255.0.0");
    Ipv4InterfaceContainer ifaces = address.Assign(devices);
    // Real drones would have learnt each other's MAC address long before: no ARP during the steps.
    NeighborCacheHelper().PopulateNeighborCache();
    for (uint32_t i = 0; i < n; ++i)
    {
        g_droneOf[ifaces.GetAddress(i)] = i;
    }

    UdpServerHelper server(PORT);
    ApplicationContainer sink = server.Install(nodes.Get(lead));
    sink.Get(0)->TraceConnectWithoutContext("RxWithAddresses", MakeCallback(&OnReport));

    // Every sender reports at the start of every step: all at the same moment, as in SwarmRaft.
    UdpClientHelper client(ifaces.GetAddress(lead), PORT);
    client.SetAttribute("MaxPackets", UintegerValue(steps));
    client.SetAttribute("Interval", TimeValue(MilliSeconds(stepMs)));
    client.SetAttribute("PacketSize", UintegerValue(reportBytes));
    for (uint32_t i = 0; i < n; ++i)
    {
        if (i != lead)
        {
            client.Install(nodes.Get(i)).Start(Seconds(START_S));
        }
    }

    Simulator::Stop(Seconds(START_S) + MilliSeconds(stepMs * steps));
    Simulator::Run();

    std::ofstream out(outFile);
    NS_ABORT_MSG_IF(!out.is_open(), "Cannot open output file " << outFile);
    out << "step,src,leader,distance_m,received,delay_ms,in_time\n";
    for (uint32_t k = 0; k < steps; ++k)
    {
        for (uint32_t i = 0; i < n; ++i)
        {
            if (i == lead)
            {
                continue;
            }
            auto it = g_arrivals.find({k, i});
            bool got = it != g_arrivals.end();
            double delayMs = got ? it->second : std::nan("");
            out << k << ',' << i << ',' << lead << ',' << CalculateDistance(pos[i], pos[lead])
                << ',' << got << ',' << delayMs << ',' << (got && delayMs <= collectMs) << '\n';
        }
    }
    out.close();

    Simulator::Destroy();
    return 0;
}
