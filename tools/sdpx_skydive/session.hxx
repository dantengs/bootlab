#pragma once

#include "resident.hxx"
#include <cerrno>
#include <cstdint>
#include <fstream>
#include <thread>
#ifdef __linux__
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

// One private single-node session, started and reaped by the driver. The
// socket only carries control and ordinary argv. No shell or TCP listener.
namespace bootlab_session
{
inline int channel = -1;
struct Disconnected {};

#ifdef __linux__
inline void connect_driver(const std::string &key)
{
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if(key.size() != 32 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
    throw std::invalid_argument("invalid BootLab session key");
  std::memcpy(addr.sun_path+1, key.data(), key.size());
  channel = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  ucred peer{};
  socklen_t n = sizeof(peer);
  if(channel < 0 || ::connect(channel, reinterpret_cast<sockaddr *>(&addr),
                             offsetof(sockaddr_un,sun_path)+1+key.size()) ||
     ::getsockopt(channel, SOL_SOCKET, SO_PEERCRED, &peer, &n) ||
     peer.uid != ::geteuid())
    throw std::runtime_error("BootLab session unavailable");
}

inline bool reply(char code)
{
  if(El::mpi::Rank() == 0)
    {
      std::cout.flush();
      std::cerr.flush();
      if(!std::cout || !std::cerr)
        throw std::runtime_error("BootLab session log write failed");
      ssize_t n;
      do { n = ::send(channel, &code, 1, MSG_NOSIGNAL); }
      while(n < 0 && errno == EINTR);
      return n == 1;
    }
  return true;
}

inline bool read_exact(void *dst, size_t size)
{
  auto p = static_cast<char *>(dst);
  while(size)
    {
      const auto n = ::recv(channel, p, size, 0);
      if(n < 0 && errno == EINTR) continue;
      if(n <= 0) return false;
      size -= n;
      p += n;
    }
  return true;
}

// Poll only on rank zero, once at the existing checkpoint broadcast.
inline bool disconnected()
{
  if(channel < 0) return false;
  char b;
  const auto n = ::recv(channel, &b, 1, MSG_DONTWAIT | MSG_PEEK);
  return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

// Other ranks must not spin while SDPX uses the same cores for generation.
inline bool receive(std::vector<char> &message)
{
  uint32_t size = 0;
  if(!El::mpi::Rank())
    {
      // EOF is collective, including when the driver was killed. Aborting
      // rank zero alone can strand the other ranks in MPI_Test for a minute.
      size = read_exact(&size, sizeof(size)) ? ntohl(size) : 0;
    }
  MPI_Request req;
  MPI_Ibcast(&size, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD, &req);
  int done = 0;
  for(;;)
    {
      MPI_Test(&req, &done, MPI_STATUS_IGNORE);
      if(done) break;
      std::this_thread::sleep_for(std::chrono::microseconds(300));
    }
  if(!size) return false;
  if(size > 1024*1024) throw std::runtime_error("oversize BootLab request");
  message.resize(size);
  if(!El::mpi::Rank() && !read_exact(message.data(), size)) message.front() = 0;
  MPI_Bcast(message.data(), size, MPI_CHAR, 0, MPI_COMM_WORLD);
  return message.front() != 0;
}

inline bool publish()
{
  if(!interactive) return true;
  MPI_Barrier(MPI_COMM_WORLD);
  char c = 0;
  if(!El::mpi::Rank() && (!reply('?') || !read_exact(&c, 1))) c = 0;
  MPI_Bcast(&c, 1, MPI_CHAR, 0, MPI_COMM_WORLD);
  if(c == 0) throw Disconnected{};
  if(c != 'D' && c != 'M') throw std::runtime_error("invalid checkpoint disposition");
  return c == 'D';
}
#else
inline void connect_driver(const std::string &) { throw std::runtime_error("session requires Linux"); }
inline void reply(char) {}
inline bool disconnected() { return false; }
inline bool receive(std::vector<char> &) { return false; }
inline bool publish() { return true; }
#endif

struct Log
{
  std::ofstream out, err;
  std::streambuf *a = nullptr, *b = nullptr;
  std::ios saved{nullptr};

  explicit Log(const std::string &name)
  {
    if(El::mpi::Rank()) return;
    out.open(name+".out");
    err.open(name+".err");
    if(!out || !err) throw std::runtime_error("cannot open session logs");
    saved.copyfmt(std::cout);
    a = std::cout.rdbuf(out.rdbuf());
    b = std::cerr.rdbuf(err.rdbuf());
  }

  ~Log()
  {
    if(!a) return;
    std::cout.flush();
    std::cerr.flush();
    std::cout.rdbuf(a);
    std::cerr.rdbuf(b);
    std::cout.copyfmt(saved);
  }
};

template<class Run>
void serve(const std::string &key, Run run)
{
  if(!El::mpi::Rank()) connect_driver(key);
  std::vector<char> data;
  std::string mode;
  reply('R');
  while(receive(data))
    {
      std::vector<char *> fields;
      for(size_t p=0; p<data.size(); ++p)
        {
          fields.push_back(&data[p]);
          while(p<data.size() && data[p]) ++p;
          if(p==data.size()) throw std::runtime_error("truncated BootLab argument");
        }
      if(fields.size()<5) throw std::runtime_error("short BootLab request");
      if(mode.empty()) mode = fields[0];
      if(mode!=fields[0] || (mode!="mpi" && mode!="state" && mode!="resident"))
        throw std::runtime_error("invalid BootLab session mode");
      use_state = mode!="mpi";
      defer_matrices = mode=="resident";
      interactive = use_state;
      if(snapshot.valid && std::to_string(snapshot.generation)!=fields[1])
        throw std::runtime_error("resident checkpoint generation changed");
      Log logs(fields[2]);
      fields.push_back(nullptr);
      try
        {
          run(static_cast<int>(fields.size())-4, fields.data()+3);
        }
      catch(Disconnected &)
        {
          break;
        }
      MPI_Barrier(MPI_COMM_WORLD);
      reply('K');
    }
#ifdef __linux__
  if(channel >= 0) ::close(channel);
#endif
}
}
